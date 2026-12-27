"""RGB-D survey, arm selection, grasp and transport in the static two-wall scene."""
import argparse
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import least_squares, linprog
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from check_ex001_grasp import GRASP_CENTER_M, InnerPadContacts
from carry_to_cylinder import Carry
from sensor_navigation import Navigator, RecordingCarry, Sensors, geometry_profile, line_mode, rot
from run_wallx_ex001 import Rollout
from sim_camera import CAMERAS, SensorNoise, depth_gray, image_from

STEP = .035
N = 260
QUARTER = np.pi/2
# Simulation allowance for depth registration, in addition to grid quantization.
# This is an assumed tolerance, not a calibration of the physical cameras.
DEPTH_ALLOWANCE_M = .01


def set_base(s, p):
    s.model.body_pos[s.base, :2] = p[:2]
    s.model.body_quat[s.base] = np.roll(Rotation.from_euler('z',p[2]).as_quat(),1)
    mujoco.mj_forward(s.model,s.data)


def head_cloud(s, *, remove_self=False, frame=None, exposure=None):
    if exposure is None:
        rgb=image_from(s,CAMERAS[0],frame=frame)
        depth=image_from(s,CAMERAS[0],True,frame=frame)
    else:
        rgb,depth=exposure
    if remove_self:
        # Render the known robot alone from encoder FK and discard matching returns.
        option=mujoco.MjvOption()
        option.geomgroup[:]=0
        option.geomgroup[1]=1
        robot_depth=image_from(s,CAMERAS[0],True,option)
        depth=np.where(depth>=robot_depth-.006,np.nan,depth)
    h,w=depth.shape
    rows,cols=np.indices((h,w))
    c=s.model.camera(CAMERAS[0]).id
    f=h/(2*np.tan(np.deg2rad(s.model.cam_fovy[c])/2))
    rays=np.stack(((cols+.5-w/2)/f,(h/2-rows-.5)/f,-np.ones_like(depth)),axis=-1)
    return rgb,(rays*depth[:,:,None])@s.data.cam_xmat[c].reshape(3,3).T+s.data.cam_xpos[c]


def horizontal_pixels(xyz):
    normals=np.cross(xyz[2:,1:-1]-xyz[:-2,1:-1],xyz[1:-1,2:]-xyz[1:-1,:-2])
    horizontal=np.zeros(xyz.shape[:2],bool)
    horizontal[1:-1,1:-1]=abs(normals[:,:,2])>.99*np.linalg.norm(normals,axis=2)
    return horizontal


def bottle_pixels(rgb, target):
    r,g,b=rgb.astype(float).T if rgb.ndim==2 else rgb.astype(float).transpose(2,0,1)
    if target=="RedBottle":
        return (r>1.7*g+20)&(r>1.7*b+20)
    if target=="BlueBottle":
        return (b>1.8*r+20)&(b>1.5*g+16)
    if target=="GreenBottle":
        return (g>1.7*r+16)&(g>1.25*b+10)
    if target=="YellowBottle":
        return (r>1.7*b+20)&(g>1.6*b+16)&(g>.58*r)&(r>=g)
    raise ValueError(f"Unsupported bottle colour: {target}")


class ArmChecks:
    """Measure both elbows at every accepted motion sample, including base turns."""
    def __init__(self, sim):
        self.sim=sim
        m=sim.model
        def body_geoms(names):
            ids=[m.body(name).id for name in names]
            return np.flatnonzero(np.isin(m.geom_bodyid,ids))
        self.elbows={arm:body_geoms([f"{arm}_arm_link3",f"{arm}_arm_link4"]) for arm in sim.arms}
        self.obstacles={
            "body":body_geoms(["chassis_base_link","lift_link","head_yaw_link","head_pitch_link"]),
            "table":[m.geom("_PouringTabletop_Table").id],
            "walls":[m.geom("_PouringTabletop_"+name).id for name in ("LeftWall","FrontWall")],
        }
        self.vertices={}
        self.separators={}
        for i in set(np.concatenate([*self.elbows.values(),*self.obstacles.values()])):
            if m.geom_type[i]==mujoco.mjtGeom.mjGEOM_MESH:
                mesh=m.geom_dataid[i]
                start=m.mesh_vertadr[mesh]
                verts=m.mesh_vert[start:start+m.mesh_vertnum[mesh]].astype(float)
                self.vertices[i]=verts[ConvexHull(verts).vertices]
        self.mins={arm:{k:float("inf") for k in self.obstacles} for arm in sim.arms}
        self.home=sim.data.qpos.copy()
        self.idle_indices=np.array([],dtype=int)
        self.samples=0

    def select(self,active):
        s=self.sim
        idle=1-active
        self.idle_indices=s.model.jnt_qposadr[s.arm_ids[idle]+s.finger_ids[idle]]

    def interval(self,i,axes):
        m,d=self.sim.model,self.sim.data
        local_axes=d.geom_xmat[i].reshape(3,3).T @ axes
        center=d.geom_xpos[i] @ axes
        if i in self.vertices:
            p=self.vertices[i] @ local_axes
            return center+p.min(axis=0),center+p.max(axis=0)
        if m.geom_type[i]==mujoco.mjtGeom.mjGEOM_BOX:
            size=m.geom_size[i] @ abs(local_axes)
        elif m.geom_type[i]==mujoco.mjtGeom.mjGEOM_CYLINDER:
            r,h=m.geom_size[i,:2]
            size=r*np.linalg.norm(local_axes[:2],axis=0)+h*abs(local_axes[2])
        else:
            raise ValueError(f"Unsupported elbow obstacle {m.geom(i).name}")
        return center-size,center+size

    def diagonal_gap(self,i,j):
        # Find a separating plane between the convex collision meshes. Cache its
        # normal in obstacle coordinates and re-check the actual intervals each time.
        d=self.sim.data
        R=d.geom_xmat[j].reshape(3,3)
        a=self.vertices[i] @ d.geom_xmat[i].reshape(3,3).T @ R + (d.geom_xpos[i]-d.geom_xpos[j]) @ R
        b=self.vertices[j]
        axis=self.separators.get((i,j))
        if axis is not None:
            gap=(b @ axis).min()-(a @ axis).max()
            if gap>.015: return gap
        C=np.r_[np.c_[a,np.ones(len(a)),np.ones(len(a))],np.c_[-b,-np.ones(len(b)),np.ones(len(b))]]
        sol=linprog([0,0,0,0,-1],A_ub=C,b_ub=np.zeros(len(C)),bounds=[(-1,1)]*3+[(None,None)]*2)
        if not sol.success or sol.x[4]<=1e-8: return 0.
        axis=sol.x[:3]/np.linalg.norm(sol.x[:3])
        self.separators[i,j]=axis
        return (b @ axis).min()-(a @ axis).max()

    def sample(self):
        m,d=self.sim.model,self.sim.data
        idx=self.idle_indices
        if not np.array_equal(d.qpos[idx],self.home[idx]):
            raise ValueError("Parked-arm joint or gripper moved")
        d.qpos[idx]=self.home[idx]  # paired stationary joint target in this kinematic simulation
        # A gap on any unit axis certifies separation of the entire convex shapes.
        # Use both room and chassis axes so the bound works during base rotations.
        axes=np.column_stack((np.eye(3),d.xmat[self.sim.base].reshape(3,3)[:,:2]))
        ranges={i:self.interval(i,axes) for i in set(np.concatenate(
            [*self.elbows.values(),*self.obstacles.values()]))}
        for arm,geoms in self.elbows.items():
            for kind,objects in self.obstacles.items():
                best=self.mins[arm][kind]
                for i in geoms:
                    for j in objects:
                        lo,hi=ranges[i]; ol,oh=ranges[j]
                        gap=max(np.max(lo-oh),np.max(ol-hi))
                        if gap<.015 and i in self.vertices and j in self.vertices:
                            gap=max(gap,self.diagonal_gap(i,j))
                        if gap<=0:
                            # Oblique separation can be invisible on the room and chassis axes.
                            # Test additional face directions; reject an uncertified pose.
                            axes2=np.column_stack((d.geom_xmat[i].reshape(3,3),d.geom_xmat[j].reshape(3,3)))
                            lo,hi=self.interval(i,axes2); ol,oh=self.interval(j,axes2)
                            gap=max(np.max(lo-oh),np.max(ol-hi))
                        if gap<=0:
                            raise ValueError(f"Unverified {arm} elbow clearance to {kind}: {m.geom(i).name}, {m.geom(j).name}")
                        best=min(best,gap)
                self.mins[arm][kind]=best
        self.samples+=1


class FloorMap:
    def __init__(self,hull):
        self.hull=hull
        self.free=np.zeros((N,N),bool)
        self.blocked=self.free.copy()
        self.confirmed_obstacles=self.free.copy()
        self.swept=self.free.copy()
        self.high=[]
        self.flat=[]
        self.low_faces=[]
        self.bottle_points=[]

    def update(self,s,base,observation=None):
        rgb,xyz=head_cloud(s,remove_self=True) if observation is None else observation
        horizontal=horizontal_pixels(xyz)
        rgb=rgb[::2,::2].astype(int).reshape(-1,3)
        xyz=xyz[::2,::2].reshape(-1,3)
        far=np.linalg.norm(xyz[:,:2]-base[:2],axis=1)
        keep=(far<4.2)&(np.abs(xyz[:,:2])<N*STEP/2-.05).all(axis=1)
        x=xyz[keep]; color=rgb[keep]
        idx=np.floor(x[:,:2]/STEP).astype(int)+N//2
        cells=idx[:,0]*N+idx[:,1]
        floor=abs(x[:,2])<.012
        obstacle=(x[:,2]>.025)&(x[:,2]<.56)
        eye_id=s.model.camera(CAMERAS[0]).id
        eye=s.data.cam_xpos[eye_id]
        axis=-s.data.cam_xmat[eye_id].reshape(3,3)[:,2]
        depth=(x-eye)@axis
        sigma_depth=.001*s.sensor_noise.scale*np.interp(
            depth,SensorNoise.depth_distance_m,SensorNoise.depth_sigma_mm)
        sigma_z=sigma_depth*abs(x[:,2]-eye[2])/np.maximum(depth,.001)
        firm=obstacle & (x[:,2]-3*sigma_z>.025)
        floor_hits=np.bincount(cells[floor & (sigma_z<.006)],minlength=N*N).reshape(N,N)
        hits=np.bincount(cells[obstacle],minlength=N*N).reshape(N,N)
        firm_hits=np.bincount(cells[firm],minlength=N*N).reshape(N,N)
        self.free.flat[cells[floor]]=True
        # Provisional returns block motion immediately. Only an independent
        # clear view with several precise floor returns can resolve them.
        self.confirmed_obstacles |= (firm_hits>=3) | ((firm_hits>0)&self.blocked)
        self.blocked[(floor_hits>=4)&(hits==0)&~self.confirmed_obstacles]=False
        self.blocked |= hits>0
        self.high.append(x[(x[:,2]>1.)&(x[:,2]<1.75)][::3])
        self.low_faces.append(x[(x[:,2]>.12)&(x[:,2]<.55)][::2])
        neutral=horizontal[::2,::2].ravel()[keep]&(color.min(axis=1)>85)&(np.ptp(color,axis=1)<30)
        self.flat.append(x[neutral&(x[:,2]>.45)&(x[:,2]<1.0)][::2])
        self.bottle_points.append(x[bottle_pixels(color,s.target_name)&(x[:,2]>.45)&(x[:,2]<1.1)])

    def planes(self,station):
        high=np.vstack(self.high); flat=np.vstack(self.flat)
        height=line_mode(flat[:,2],60)
        if height is None: raise ValueError('No tabletop observed')
        top=flat[abs(flat[:,2]-height)<.0015]
        # Use the visible horizontal tabletop, rejecting isolated boundary pixels.
        observed_edge=np.quantile(top[:,:2],.001,axis=0)
        # For a solid rectangular table, a seen floor cell in the interior span
        # of one axis bounds the near edge on the other, even if the lip is occluded.
        floor=(np.argwhere(self.free & ~self.blocked)-N//2+.5)*STEP
        interior=np.quantile(top[:,:2],[.05,.95],axis=0)
        outside=[]
        support=[]
        faces=np.vstack(self.low_faces)
        for axis in (0,1):
            other=1-axis
            strip=(floor[:,other]>interior[0,other]) & (floor[:,other]<interior[1,other])
            near=floor[strip & (floor[:,axis]<observed_edge[axis]),axis]
            floor_limit=float(np.max(near)-STEP/2-DEPTH_ALLOWANCE_M) if len(near) else None
            # A visible vertical face directly constrains the outline. Associate
            # it with the observed top and require support across width and height.
            candidate=faces[(np.abs(faces[:,axis]-observed_edge[axis])<.12)
                            &(faces[:,other]>interior[0,other])&(faces[:,other]<interior[1,other])]
            plane=line_mode(candidate[:,axis],30)
            if plane is not None:
                close=candidate[np.abs(candidate[:,axis]-plane)<.009]
                if np.ptp(close[:,2])>.12 and np.ptp(close[:,other])>.08:
                    face_limit=float(np.quantile(close[:,axis],.01)-DEPTH_ALLOWANCE_M)
                    if floor_limit is not None and floor_limit>plane+DEPTH_ALLOWANCE_M:
                        raise ValueError("Table face and floor observations disagree")
                    outside.append(face_limit)
                    support.append("vertical face")
                    continue
            if floor_limit is None:
                raise ValueError("No observed floor or vertical face to bound the near table edge")
            outside.append(floor_limit)
            support.append("floor")
        x,y=observed_edge
        back=line_mode(high[high[:,0]<station[0]-.15,0],25)
        side=line_mode(high[high[:,1]<y-.25,1],25)
        if back is None or side is None: raise ValueError(f'Wall fit missing: {back}, {side}')
        band=flat[np.abs(flat[:,2]-height)<.009,2]
        upper=float(np.quantile(band,.99)+DEPTH_ALLOWANCE_M)
        return SimpleNamespace(edge_x=float(x),edge_y=float(y),height=height,back=back,side=side,
                               outer_x=outside[0],outer_y=outside[1],upper_z=upper,edge_support=support,
                               center_y=float(np.mean(np.quantile(top[:,1],[.001,.999]))))

    def footprint(self,pose):
        center=np.floor(pose[:2]/STEP).astype(int)+N//2
        extent=int(np.ceil(np.linalg.norm(self.hull.points,axis=1).max()/STEP))+2
        delta=np.arange(-extent,extent+1)
        dx,dy=np.meshgrid(delta,delta,indexing='ij')
        cells=np.stack((center[0]+dx.ravel(),center[1]+dy.ravel()),axis=1)
        local=((cells-N//2+.5)*STEP-pose[:2])@rot(pose[2])
        planes=self.hull.equations
        cells=cells[(local@planes[:,:2].T+planes[:,2]<=STEP/np.sqrt(2)).all(axis=1)]
        i,j=cells.T
        return (self.free[i,j]|self.swept[i,j])&~self.blocked[i,j],cells

    def mark_base(self,pose):
        # These cells were already occupied by the chassis at reset or during
        # a collision-checked scan turn. Keep this evidence separate from RGB-D floor.
        _,cells=self.footprint(pose)
        self.swept[tuple(cells.T)]=True

    def require_path(self,start,end):
        steps=max(2,int(np.ceil(max(np.linalg.norm(end[:2]-start[:2])/.012,abs(end[2]-start[2])/.04))))
        for t in np.linspace(0,1,steps+1):
            p=start+t*(end-start)
            clear,cells=self.footprint(p)
            if not clear.all():
                missing=cells[~clear][:4]
                raise ValueError(f'Unobserved or blocked chassis sweep at {p}, cells {(missing-N//2+.5)*STEP}, free {clear.mean():.3f}')

    def fit_bottle(self,pts,eye,top,s):
        half=s.model.geom(s.target_name).size[1]
        radius=s.model.geom(s.target_name).size[0]
        # The measured tabletop only selects a broad band of bottle side pixels.
        side=pts[(pts[:,2]>top+.014)&(pts[:,2]<top+2*half-.012),:2]
        if len(side)<18: raise ValueError(f'Too few target side observations: {len(side)}')
        seed=np.median(side,axis=0)
        ray=seed-eye[:2]
        fit=least_squares(lambda c:np.linalg.norm(side-c,axis=1)-radius,
                          seed+radius*ray/np.linalg.norm(ray),loss='soft_l1',f_scale=.0008)
        if np.median(abs(fit.fun))>.003: raise ValueError('Bottle cylinder fit rejected')
        return fit.x


def observe_bottle(s,grid,height,*,grasp_height=False,observation=None):
    rgb,xyz=head_cloud(s) if observation is None else observation
    cam=s.model.camera(CAMERAS[0]).id
    mask=bottle_pixels(rgb,s.target_name)
    points=xyz[mask]
    center=grid.fit_bottle(points,s.data.cam_xpos[cam],height,s)
    if not grasp_height:
        return center
    radius,half=s.model.geom(s.target_name).size[:2]
    # Fit a horizontal band to the coloured shoulder between neck and side.
    # Per-pixel normals amplify millimetre depth jitter on the narrow shoulder.
    offset=points[:,:2]-center
    radial=np.linalg.norm(offset,axis=1)
    shoulder_mask=((radial>.78*radius)&(radial<.94*radius)
                   &(points[:,2]>height+half)&(points[:,2]<height+3*half))
    ring=points[shoulder_mask]
    shoulder=line_mode(ring[:,2],18)
    if shoulder is None:
        raise ValueError("Insufficient visible bottle shoulder for grasp height")
    support=ring[abs(ring[:,2]-shoulder)<.0035]
    if len(support)<12 or np.linalg.norm(np.ptp(support[:,:2],axis=0))<radius:
        raise ValueError("Bottle shoulder height lacks spatially distributed depth support")
    return np.r_[center,shoulder-half]


class Episode:
    def __init__(self,sim,base):
        self.s=sim
        self.base=base.copy()
        self.frames=[]
        self.maps=[]
        self.precheck=0
        self.step_min=10.
        self.checks=ArmChecks(sim)
        set_base(sim,base)
        self.checks.sample()
        self.record('At the short edge, facing the table')

    def record(self,label):
        self.frames.append((label,self.base.copy(),self.s.data.qpos.copy(),len(self.maps)-1))

    def move(self,goal,label,hold=None,*,survey_grid=None):
        start=self.base.copy()
        change=goal-start
        if abs(change[:2]@[-np.sin(start[2]),np.cos(start[2])])>1e-6:
            raise ValueError(f'Lateral motion: {start}, {goal}')
        if hold is not None:
            hold.drive(goal,label)
            for stage,base,q,_ in hold.samples[self.held_index::6]:
                self.frames.append((stage,base,q,len(self.maps)-1))
            self.held_index=len(hold.samples)
        else:
            steps=max(2,int(np.ceil(max(np.linalg.norm(change[:2])/.018,abs(change[2])/.04))))
            for i,t in enumerate(np.linspace(0,1,steps+1)[1:]):
                self.base=start+t*change
                set_base(self.s,self.base)
                self.checks.sample()
                fingers,blocked=self.s.contacts()
                if blocked or any(fingers): raise ValueError(f'Approach collision: {label}, {self.base}, {blocked} {fingers}')
                if survey_grid is not None:
                    survey_grid.mark_base(self.base)
                    # With the head pitched down, collect the near-floor strip
                    # continuously round the chassis, including between cardinal views.
                    if i%3==0 or i==steps-1:
                        self.observe(survey_grid)
                self.precheck+=1
                if i%2==0 or i==steps-1: self.record(label)
        self.base=goal.copy()

    def head(self,goal,label):
        s=self.s; start=s.data.qpos[s.head].copy()
        goal=np.clip(goal,*s.model.jnt_range[s.head_ids].T)
        for t in np.linspace(0,1,max(2,int(np.ceil(np.max(abs(goal-start))/.095)))+1)[1:]:
            s.data.qpos[s.head]=start+t*(goal-start)
            mujoco.mj_forward(s.model,s.data)
            self.checks.sample()
            if s.contacts()[1]: raise ValueError(f'Head scan collision {s.contacts()[1]}')
            self.record(label)

    def observe(self,grid):
        grid.update(self.s,self.base)
        point=self.s.data.cam_xmat[self.s.model.camera(CAMERAS[0]).id].reshape(3,3)[:,2]
        print('scan',self.base.round(2),self.s.data.qpos[self.s.head].round(2),'dir',-point.round(2),'floor',grid.free.sum(),'high',len(grid.high[-1]),'target',len(grid.bottle_points[-1]),flush=True)
        self.maps.append((grid.free.copy(),grid.blocked.copy(),grid.swept.copy()))
        self.record('Record RGB-D floor')

    def scan(self,grid,angles):
        for yaw,pitch in angles:
            self.head(np.deg2rad([yaw,pitch]),'Scan retreat corridor')
            self.observe(grid)


def grasp(s,ep,aim,arm,*,pitch=20,yaw=0):
    d,m=s.data,s.model
    ctrl=np.r_[s.lift_pos,m.jnt_qposadr[s.arm_ids[arm]]]
    limits=m.jnt_range[[m.joint("lift_joint").id,*s.arm_ids[arm]]].T
    mount=s.mounts[arm]
    desired=Rotation.from_euler("ZY",[yaw,pitch],degrees=True)
    seed=np.array([.379,.65 if arm==0 else -.65,1.1,-1.2,.3,0,0])
    goal=aim+[0,0,.040 if s.target_name=="YellowBottle" else .025]
    for k,point in enumerate(np.linspace(goal+[0,0,.12],goal,21)):
        start=d.qpos.copy()
        def err(q):
            d.qpos[ctrl]=q
            mujoco.mj_forward(m,d)
            ori=Rotation.from_matrix(d.xmat[mount].reshape(3,3))
            tip=d.xpos[mount]+ori.apply(GRASP_CENTER_M)
            return np.r_[tip-point,.13*(desired.inv()*ori).as_rotvec(),.0005*(q-seed)]
        sol=least_squares(err,np.clip(seed,*limits),bounds=limits,max_nfev=100)
        if np.linalg.norm(err(sol.x)[:3])>.001: raise ValueError('Grasp IK tolerance')
        seed=sol.x.copy()
        d.qpos[:]=start
        for t in np.linspace(0,1,31 if k==0 else 4)[1:]:
            d.qpos[ctrl]=start[ctrl]+t*(seed-start[ctrl])
            if k==0:
                s.set_gripper(arm,1+t*(.58-1))
            mujoco.mj_forward(m,d)
            ep.checks.sample()
            fingers,blocked=s.contacts()
            if blocked or any(fingers): raise ValueError(f'Pregrasp collision {blocked} {fingers}')
            ep.record('Approach '+s.target_name)
    pads=InnerPadContacts(m,s.arms[arm],s.target_name)
    for opening in np.linspace(.58,.12,93):
        s.set_gripper(arm,opening)
        mujoco.mj_forward(m,d)
        ep.checks.sample()
        fingers,blocked=s.contacts()
        if blocked or fingers[1-arm]: raise ValueError(f'Grasp closure collision: {blocked}')
        ep.record('Close on inner rubber pads')
        if len(fingers[arm])==2:
            if not pads.valid(pads.measure(d)):
                raise ValueError('Contact outside the inner finger pads')
            return d.qpos.copy()
    raise ValueError('Grasp closed without bilateral bottle contact')


def run(args):
    out=args.output; out.mkdir(exist_ok=False)
    # Fixed reset, independent of target colour and chosen arm.
    reference=np.array([-1.,.06,0.])
    station=reference.copy()
    station[:2]+=rot(station[2]) @ np.array([0.,args.start_left_m])
    s=Rollout(json.loads(args.geometry.read_text()),out,initial_base=(*station[:2],0.),
              target_name=getattr(args,"target","BlueBottle"), sensor_noise=SensorNoise.from_args(args))
    try:
        for i in range(s.model.ngeom):
            s.model.geom_group[i]=int(s.model.geom(i).name.startswith('robot_'))
        # Both compact parking poses are part of the simulated reset. No arm
        # repositioning is hidden between the first frame and the survey turn.
        for joints in s.arm_ids:
            s.data.qpos[s.model.jnt_qposadr[joints]]=[.0723,.1154,-.4387,-.1021,-.2639,.2063]
        set_base(s,station)
        fingers,blocked=s.contacts()
        if any(fingers) or blocked: raise ValueError(f'Initial posture collision: {fingers}, {blocked}')
        robot=RecordingCarry(s,s.data.qpos.copy())
        own=geometry_profile(robot,robot.base[:2])
        chassis=ConvexHull(np.vstack([xy for z,xy in own if z<.29]))
        ep=Episode(s,station)
        grid=FloorMap(chassis)
        grid.mark_base(station)
        ep.scan(grid,[(0,15),(-65,34),(65,34),(0,34)])
        for heading in (-90,-180,-270,-360):
            ep.head(np.deg2rad([0,35]),'Look down along the chassis')
            ep.move(np.r_[station[:2],np.deg2rad(heading)],'Turn in place to survey',survey_grid=grid)
            angles=[(0,-25)] if heading!=-360 else [(0,14.324)]
            ep.scan(grid,angles)
        # -360 degrees and zero describe the same physical heading.
        ep.base=station.copy()
        set_base(s,station)
        chart=grid.planes(station)
        print("measured",vars(chart), "target pixels",len(np.vstack(grid.bottle_points)),flush=True)
        coarse=observe_bottle(s,grid,chart.height)
        print('initial survey',vars(chart),'target',coarse,flush=True)
        start_q=s.data.qpos.copy()
        choices={}
        feasible=[]
        for arm,name in enumerate(s.arms):
            s.data.qpos[:]=start_q
            set_base(s,station)
            trial=copy.copy(ep)
            trial.frames=ep.frames.copy()
            trial.maps=ep.maps.copy()
            trial.checks=copy.copy(ep.checks)
            trial.checks.mins=copy.deepcopy(ep.checks.mins)
            trial.checks.select(arm)
            try:
                report=plan_with_arm(s,trial,copy.deepcopy(grid),chart,coarse,station,arm)
            except ValueError as exc:
                choices[name]={"feasible":False,"reason":str(exc)}
                print("REJECT",name,exc,flush=True)
                continue
            offset=report["lateral_reach_error_m"]
            clearance=min(min(distances.values()) for distances in trial.checks.mins.values())
            choices[name]={"feasible":True,"lateral_reach_error_m":offset,"elbow_margin_m":clearance}
            feasible.append((offset,-clearance,arm,trial,report))
            print("FEASIBLE",name,choices[name],flush=True)
        if not feasible:
            raise ValueError(f"No verified arm trajectory: {choices}")
        # Both arms start at the same base pose. Prefer a target nearer the
        # active shoulder's working line, then the larger elbow clearance.
        _,_,_,winner,report=min(feasible,key=lambda item:item[:3])
        s.data.qpos[:]=winner.frames[-1][2]
        set_base(s,winner.base)
        report.update(target=s.target_name,candidates=choices,reference_base=reference.tolist(),
                      start_left_m=args.start_left_m)
        (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False))
        print("PASS",report,flush=True)
        if getattr(args,"video",True):
            render_episode(s,winner,out)
    finally:
        s.renderer.close()


def plan_with_arm(s,ep,grid,chart,coarse,station,arm):
    pick=station.copy()
    lateral_error=abs(coarse[1]-pick[1]-(.266 if arm==0 else -.266))
    if any(not np.array_equal(f[1][:2],station[:2]) for f in ep.frames):
        raise ValueError("Base translated before grasp")
    ep.head(np.array([0.,.25]),'Localize bottle and rim')
    aim=observe_bottle(s,grid,chart.height,grasp_height=True)
    # Only the registered RGB and depth fitting routine is used here.
    camera=SimpleNamespace(s=s,origin=np.zeros(2))
    corner=np.array([(chart.outer_x+chart.back)/2,(chart.outer_y+chart.side)/2])
    turn1=np.array([corner[0],pick[1],0.])
    turn2=np.r_[corner,QUARTER]
    print('pick',pick,'corners',turn1,turn2,flush=True)
    # Freeze the pre-grasp evidence and verify the full chassis sweep of the retreat.
    for a,b in [(pick,turn1),(turn1,np.r_[turn1[:2],QUARTER]),(np.r_[turn1[:2],QUARTER],turn2),(turn2,np.r_[corner,0.])]:
        grid.require_path(a,b)
    survey_views=len(ep.maps)
    pre_cells=int((grid.free&~grid.blocked).sum())
    pitch=45 if s.target_name=='YellowBottle' else 20
    closed=grasp(s,ep,aim,arm,pitch=pitch)
    c=Carry(s,closed,require_inner_pad=True,arm_index=arm,on_sample=ep.checks.sample)
    # Two lifts: lift off the tray upright, then raise for travel.
    c.align(c.d.xpos[s.target].copy()+[0,0,.12])
    raised=c.d.qpos[c.control].copy(); raised[0]+=.15
    c.joints(raised,'Lift for transport')
    for stage,b,q,_ in c.samples[::6]:
        ep.frames.append(('Lift '+s.target_name,b,q,len(ep.maps)-1))
    ep.held_index=len(c.samples)
    parts=geometry_profile(c,pick[:2])
    _,rim,_=Sensors.vision(camera)
    envelope=SimpleNamespace(edge_x=chart.outer_x,edge_y=chart.outer_y,height=chart.upper_z,
                             back=chart.back,side=chart.side)
    planner=Navigator(envelope,parts,rim,c.d.xpos[s.target,:2]-pick[:2])
    dock=planner.dock
    survey_x=(corner[0]+dock[0])/2
    route=[(turn1,'Reverse on surveyed floor'),(np.r_[turn1[:2],QUARTER],'Turn at short edge'),
           (turn2,'Reverse around table corner'),(np.r_[corner,0.],'Turn into long aisle'),
           (np.r_[survey_x,corner[1],0.],'Carry alongside table'),
           (np.r_[dock[0],corner[1],0.],'Carry alongside table'),
           (np.r_[dock[0],corner[1],QUARTER],'Face measuring cylinder'),
           (np.r_[dock,QUARTER],'Approach cylinder')]
    for idx,(end,label) in enumerate(route):
        if idx==4:
            ep.scan(grid,[(0,-15),(-50,0),(55,0),(40,23),(26,34),(-30,25),(0,14.324)])
        if idx==5:
            # At the midpoint the docking turn is visible at close range. Refine
            # its floor coverage before driving past it and turning with the bottle.
            ep.scan(grid,[(35,30),(65,30),(15,24),(0,14.324)])
        a=ep.base.copy()
        grid.require_path(a,end)
        count=max(2,int(np.ceil(max(np.linalg.norm(end[:2]-a[:2])/.02,abs(end[2]-a[2])/.035))))
        margin=min(planner.clearance(a+(end-a)*t) for t in np.linspace(0,1,count+1))
        if margin<.04: raise ValueError(f'{label}: predicted clearance {margin}')
        ep.step_min=min(ep.step_min,margin)
        ep.move(end,label,c)
    _,rim,_=Sensors.vision(camera)
    c.align(np.r_[rim[:2],c.d.xpos[s.target,2]])
    c.align(rim+[0,0,.05+s.model.geom(s.target_name).size[1]])
    for stage,b,q,_ in c.samples[ep.held_index::4]:
        ep.frames.append(('Align above cylinder',b,q,len(ep.maps)-1))
    ep.record('Bottle above cylinder')
    geoms=[i for i in range(s.model.ngeom) if 'MeasuringCylinder_Wall_' in s.model.geom(i).name]
    truth=s.data.geom_xpos[geoms].mean(axis=0)
    truth[2]=max(s.data.geom_xpos[i,2]+s.model.geom_size[i,2] for i in geoms)
    held=s.data.xpos[s.target].copy()
    error=float(np.linalg.norm(held[:2]-truth[:2]))
    gap=float(held[2]-s.model.geom(s.target_name).size[1]-truth[2])
    states=np.array([f[2] for f in ep.frames]+[x[2] for x in c.samples])
    idle=ep.checks.idle_indices
    right=s.model.jnt_qposadr[s.arm_ids[1]+s.finger_ids[1]]
    min_lift=float(states[:,s.lift_pos].min())
    idle_delta=float(np.max(abs(states[:,idle]-ep.checks.home[idle])))
    if error>.005 or abs(gap-.05)>.005 or min_lift<.33 or idle_delta!=0:
        raise ValueError(f'Endpoint or posture verification: {error}, {gap}, {min_lift}, {idle_delta}')
    report=dict(passed=True,observed_planes=vars(chart),survey_frames_before_grasp=survey_views,
                initial_base=station.tolist(),grasp_base=pick.tolist(),pregrasp_base_translation_m=0.,
                swept_cells_before_grasp=int(grid.swept.sum()),
                mapped_free_cells_before_grasp=pre_cells,grid_m=STEP,initial_survey_views=survey_views,chassis_radius_m=float(np.linalg.norm(grid.hull.points,axis=1).max()),
                reverse_m=[float(pick[0]-turn1[0]),float(turn1[1]-turn2[1])],
                route=[(label,b.tolist()) for b,label in route],camera_bottle=aim.tolist(),
                rim=truth.tolist(),estimated_rim=rim.tolist(),error_m=error,bottom_gap_m=gap,
                min_lift_m=min_lift,right_arm_held=bool(np.all(states[:,right]==ep.checks.home[right])),
                active_arm=s.arms[arm],parked_arm=s.arms[1-arm],parked_max_joint_delta=idle_delta,carry_samples=len(c.samples),
                carry_min_core_to_table_m=c.min_core,carry_min_wall_m=c.min_walls,
                finger_pad_contact_ranges=c.pad_ranges,approach_samples=ep.precheck,elbow_min_m=ep.checks.mins,checked_samples=ep.checks.samples,
                lateral_reach_error_m=float(lateral_error))
    return report

def render_episode(s,ep,out):
    cams=mujoco.MjvCamera()
    cams.lookat[:]=[-.45,.03,.55]; cams.distance=4.65; cams.azimuth=233; cams.elevation=-44
    report=json.loads((out/'report.json').read_text())
    rim_cam=mujoco.MjvCamera()
    rim_cam.lookat[:]=np.array(report['estimated_rim'])+[0,0,.055]
    rim_cam.distance=.58;rim_cam.azimuth=212;rim_cam.elevation=-12
    grasp_cam=mujoco.MjvCamera()
    grasp_cam.lookat[:]=np.array(report['camera_bottle'])+[0,0,.07]
    grasp_cam.distance=.86;grasp_cam.azimuth=222;grasp_cam.elevation=-24
    try:
        font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',17)
    except OSError:
        font=ImageFont.load_default()
    def pix(xy):
        return (int(234+(xy[0]+.45)*67),int(145-(xy[1]-.18)*67))
    pictures={}
    def map_view(frame,path):
        _,base,_,idx=frame
        if idx not in pictures:
            bg=Image.new('RGB',(448,252),'#25303b')
            if idx>=0:
                draw=ImageDraw.Draw(bg)
                free,occupied,swept=ep.maps[idx]
                for mask,color in [(swept,'#8d9abf'),(free,'#80bdab'),(occupied,'#edab75')]:
                    for cell in np.argwhere(mask):
                        xy=(cell-N//2+.5)*STEP
                        x,y=pix(xy)
                        draw.rectangle((x-1,y-1,x+1,y+1),fill=color)
            pictures[idx]=bg
        bg=pictures[idx].copy(); draw=ImageDraw.Draw(bg)
        if report.get('start_left_m',0):
            rx,ry=pix(np.array(report['reference_base'][:2]))
            draw.line((rx-5,ry-5,rx+5,ry+5),fill='white',width=2)
            draw.line((rx-5,ry+5,rx+5,ry-5),fill='white',width=2)
        if len(path)>1: draw.line(path,fill='#a02951',width=3)
        x,y=pix(base[:2]); arrow=pix(base[:2]+.18*np.array([np.cos(base[2]),np.sin(base[2])]))
        draw.ellipse((x-5,y-5,x+5,y+5),fill='#fff58d',outline='#393826')
        draw.line([(x,y),arrow],fill='#ffea55',width=3)
        draw.rectangle((0,228,448,252),fill='#1a2730')
        draw.text((8,230),'Mint: floor   |   Blue: swept   |   Orange: obstacle',font=font,fill='white')
        return bg
    frames=ep.frames
    selected=[f for i,f in enumerate(frames) if i%2==0 or i+1==len(frames) or f[0]!=frames[max(0,i-1)][0]]
    selected=[selected[0]]*8+selected+[selected[-1]]*24
    path=[];ranges={}
    with imageio.get_writer(out/'camera-survey.mp4',fps=15,codec='libx264',ffmpeg_log_level='error') as video:
        for num,frame in enumerate(selected):
            label,base,q,_=frame; path.append(pix(base[:2]))
            s.data.qpos[:]=q;set_base(s,base)
            canvas=Image.new('RGB',(1344,608),'#19232c');draw=ImageDraw.Draw(canvas)
            close=label in ('Align above cylinder','Bottle above cylinder')
            picking=label in ('Close on inner rubber pads','Lift '+report['target']) or (
                label=='Approach '+report['target'] and np.linalg.norm(base[:2]-np.array(report['camera_bottle'])[:2])<.72)
            overview=image_from(s,rim_cam if close else grasp_cam if picking else cams)
            head=image_from(s,CAMERAS[0],preview=True); dep=image_from(s,CAMERAS[0],True,preview=True)
            dep=depth_gray(dep,.18,2.75)
            tiles=[('Rim close-up (viewer)' if close else 'Grasp close-up (viewer)' if picking else 'Overview (viewer)',Image.fromarray(overview)),
                   ('Head RGB-D floor map / base path',map_view(frame,path)),('Head RGB',Image.fromarray(head)),
                   ('Left wrist RGB',Image.fromarray(image_from(s,CAMERAS[1],preview=True))),
                   ('Right wrist RGB',Image.fromarray(image_from(s,CAMERAS[2],preview=True))),('Head depth',Image.fromarray(dep))]
            draw.text((10,5),f'{num/15:05.1f}s  |  {report["target"]}  |  {report["active_arm"]} arm active / {report["parked_arm"]} held  |  {label}',font=font,fill='white')
            for k,(title,im) in enumerate(tiles):
                x=k%3*448; y=34+k//3*284
                canvas.paste(im.resize((448,252)),(x,y+25))
                draw.text((x+8,y),title,font=font,fill='#ccd9e3')
            video.append_data(np.asarray(canvas))
            if label not in ranges:ranges[label]=num/15
    canvas.save(out/'end.jpg')
    (out/'chapters.json').write_text(json.dumps(ranges,indent=2))
    print('encoded',len(selected),'frames',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    SensorNoise.add_arguments(p)
    p.add_argument('geometry',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--target', choices=('RedBottle','BlueBottle','YellowBottle'), default='BlueBottle')
    p.add_argument('--start-left-m',type=float,default=0.,help='Leftward offset from the short-edge reset in robot coordinates (m)')
    p.add_argument('--no-video', dest='video', action='store_false')
    run(p.parse_args())
