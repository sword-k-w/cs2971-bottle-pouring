"""Transport experiment with additional synthetic range sensors in a two-wall scene.

The controller uses start-relative odometry, a partial planar scan, rear ultrasound,
head RGB-D, and a robot/payload footprint from forward kinematics. Scene geometry
is used by the sensor backend and the independent post-run evaluator only.
The range channels are virtual and were not verified as available on the robot.
"""
import argparse
import json
import time
from pathlib import Path

import mujoco
import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull

from carry_to_cylinder import Carry, render
from sim_camera import SensorNoise, image_from
from run_wallx_ex001 import Rollout


HALF_TURN = np.pi / 2
BUFFER = .04


def rot(yaw):
    return np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])


class RecordingCarry(Carry):
    """Environment execution only. No collision oracle in the control loop."""
    def record(self, stage):
        self.samples.append((stage, self.base.copy(), self.d.qpos.copy(), None))


class Sensors:
    def __init__(self, sim, origin):
        self.s, self.origin = sim, origin.copy()
        self.angles = np.deg2rad(np.linspace(-90, 90, 361))
        self.mask = np.array([0, 1, 0, 0, 0, 0], dtype=np.uint8)
        # Scene-only ray queries model external returns. The forward scan is
        # restricted to the exposed semicircle; rear range comes from other mounts.
        for i in range(sim.model.ngeom):
            if sim.model.geom_bodyid[i] == 0 and sim.model.geom(i).name != "ground":
                sim.model.geom_group[i] = 1

    def rays(self, link, directions, limit):
        s = self.s
        body = s.model.body(link).id
        R = s.data.xmat[body].reshape(3, 3)
        vectors = np.ascontiguousarray(directions @ R.T, dtype=float)
        location = s.data.xpos[body].copy()
        count = len(vectors)
        ranges = np.empty(count)
        ids = np.empty(count, dtype=np.int32)
        mujoco.mj_multiRay(s.model, s.data, location, vectors.ravel(), self.mask, True, -1,
                           ids, ranges, None, count, limit)
        return location, vectors, ranges

    def scan(self, drop_rear=False):
        angles = self.angles
        dirs = np.c_[np.cos(angles), np.sin(angles), np.zeros_like(angles)]
        loc, vec, distance = self.rays("a_d_laser", dirs, 4.)
        valid = (distance >= .05) & (distance < 4.)
        cloud = (loc + vec[valid] * distance[valid, None])[:, :2] - self.origin
        rear = []
        if not drop_rear:
            for side in ("left", "right"):
                fan = np.deg2rad(np.arange(-8, 9, 2))
                loc, vec, ranges = self.rays(side + "_rear_ultrasonic_link",
                                            np.c_[np.cos(fan), np.sin(fan), np.zeros_like(fan)], 2.5)
                good = ranges[(ranges > .035) & (ranges < 2.5)]
                if len(good):
                    # Only the shortest echo is observable; its bearing is uncertain.
                    dist = float(good.min())
                    end = loc + vec[len(fan)//2] * dist
                    rear.append((dist, end[:2]-self.origin))
        return cloud, rear

    def vision(self, observation=None):
        s = self.s
        cam = s.model.camera("camera_front").id
        rotation = s.data.cam_xmat[cam].reshape(3,3)
        eye = s.data.cam_xpos[cam]
        if observation is None:
            rgb = image_from(s, "camera_front")
            depth = image_from(s, "camera_front", depth=True)
            h, w = depth.shape
            i, j = np.indices((h, w))
            f = h / (2*np.tan(np.deg2rad(s.model.cam_fovy[cam])/2))
            camera_xyz = np.stack(((j+.5-w/2)*depth/f, (h/2-i-.5)*depth/f, -depth), axis=-1)
            xyz = camera_xyz @ rotation.T + eye
        else:
            rgb, xyz = observation
            depth = (xyz-eye) @ -rotation[:,2]
        xyz = xyz - np.r_[self.origin, 0.]
        z = xyz[:,:,2]
        r,g,b = rgb.astype(float).transpose(2,0,1)
        neutral = (rgb.min(axis=2)>80) & (np.ptp(rgb,axis=2)<35) & (z>.35) & (z<1.15)
        bins = np.arange(.35,1.16,.008)
        counts, _ = np.histogram(z[neutral], bins)
        if counts.max() < 150: raise ValueError("tabletop depth support missing")
        k = counts.argmax()
        top = float(np.median(z[neutral & (z>=bins[k]) & (z<bins[k+1])]))
        cyan = (g>r+3)&(b>g+2)&(b>r+7)&(z>top+.055)&(z<top+.20)&(depth<3)
        components, _ = ndimage.label(cyan)
        best = None
        for component, box in enumerate(ndimage.find_objects(components),1):
            if box is None: continue
            pts = xyz[box][components[box]==component]
            if len(pts)<20:
                continue
            # A single noisy border return must not set an object's diameter or rim height.
            lo,hi = np.quantile(pts,[.05,.95],axis=0)
            rim_z = np.quantile(pts[:,2],.99) if s.sensor_noise.scale else pts[:,2].max()
            if hi[2]-lo[2]<.045 or not .155<rim_z-top<.197 or max(hi[:2]-lo[:2])>.043:
                continue
            seen = np.median(pts[:,:2],axis=0)
            ray = seen - (s.data.cam_xpos[cam,:2]-self.origin)
            distance = np.median(depth[box][components[box]==component])
            sigma = s.sensor_noise.scale * .001 * np.interp(
                distance, SensorNoise.depth_distance_m, SensorNoise.depth_sigma_mm)
            fit = least_squares(lambda c: np.linalg.norm(pts[:,:2]-c,axis=1)-.0125,
                                seen+.0125*ray/np.linalg.norm(ray),loss="soft_l1",f_scale=.001)
            if np.median(np.abs(fit.fun))>max(.0015,min(.006,.65*sigma)): continue
            if best is None or len(pts)>best[0]:
                best=(len(pts),np.r_[fit.x,rim_z])
        if best is None: raise ValueError("color/depth cylinder fit missing")
        return top,best[1],best[0]


def line_mode(values, minimum):
    if len(values)<minimum: return None
    # Overlapping bins prevent a surface on a bin boundary from losing support.
    sorted_v=np.sort(values)
    end=np.searchsorted(sorted_v,sorted_v+.009)
    support=end-np.arange(len(values)); k=int(support.argmax())
    if support[k]<minimum: return None
    return float(np.median(sorted_v[k:end[k]]))


class LocalMap:
    """Orthogonal static table and two walls, estimated in the initial grasp frame."""
    def __init__(self, cloud, rear, height):
        self.height=height
        if len(rear)!=2: raise ValueError("missing rear coverage at initialization")
        self.back=float(np.median([p[0] for _,p in rear]))
        self.edge_x=line_mode(cloud[(cloud[:,0]>.10)&(np.abs(cloud[:,1])<.25),0],12)
        if self.edge_x is None: raise ValueError("short edge not seen")
        face=cloud[np.abs(cloud[:,0]-self.edge_x)<.012]
        ordered=np.sort(face[:,1])
        segments=np.split(ordered,np.flatnonzero(np.diff(ordered)>.055)+1)
        front=max(segments,key=len)
        self.edge_y=float(front[0]-.008)
        self.side=line_mode(cloud[cloud[:,1]<self.edge_y-.1,1],8)
        if self.side is None: raise ValueError("side wall not seen")

    def update(self, cloud, rear, odom):
        for axis, key in ((0,"edge_x"),(1,"edge_y"),(0,"back"),(1,"side")):
            val=getattr(self,key)
            pts=cloud[np.abs(cloud[:,axis]-val)<.10]
            if key=="edge_x": pts=pts[pts[:,1]>self.edge_y-.02]
            if key=="edge_y": pts=pts[pts[:,0]>self.edge_x-.02]
            obs=line_mode(pts[:,axis],8)
            if obs is not None and np.ptp(pts[np.abs(pts[:,axis]-obs)<.01,1-axis])>.07:
                setattr(self,key,.75*val+.25*obs)
        if abs(odom[2])<.015 and len(rear)==2:
            xs=[p[0] for _,p in rear]
            if np.ptp(xs)<.05: self.back=.5*self.back+.5*np.mean(xs)


def geometry_profile(carry, origin):
    """Known grasped robot geometry only, in base coordinates at heading zero."""
    parts=[]
    for i in carry.robot+carry.cargo:
        R=carry.d.geom_xmat[i].reshape(3,3)
        center=carry.d.geom_xpos[i].copy()
        center[:2]-=origin
        if i in carry.meshes:
            pts=carry.meshes[i] @ R.T+center
        else:
            radius, half=carry.m.geom_size[i,:2]
            angles=np.linspace(0,2*np.pi,17)[:-1]
            rad=radius/np.cos(np.pi/16)
            ring=np.c_[rad*np.cos(angles),rad*np.sin(angles)]
            pts=np.vstack([np.c_[ring,np.full(16,h)] for h in (-half,half)]) @ R.T+center
        xy=np.unique(pts[:,:2].round(7),axis=0)
        parts.append((float(pts[:,2].min()),xy[ConvexHull(xy).vertices]))
    return parts


class Navigator:
    def __init__(self, chart, parts, target, cargo_xy):
        self.map,self.parts=chart,parts
        self.target=target
        self.dock=target[:2] - rot(HALF_TURN)@cargo_xy - [.04,.035]
        self.phase=0
        self.events=[]
        self.trace=[]
        self.names=("Back to corridor center","Turn at short edge","Reverse past corner",
                    "Turn to long aisle","Follow long aisle","Face receiving tray","Approach tray")

    def clearance(self, pose):
        m=self.map
        best=10.
        transform=rot(pose[2])
        for low,verts in self.parts:
            points=verts@transform.T+pose[:2]
            lo=points.min(axis=0); hi=points.max(axis=0)
            # Table occupies the observed +X,+Y quadrant; conservative beyond its far edges.
            table=np.linalg.norm(np.maximum([m.edge_x-hi[0],m.edge_y-hi[1],low-m.height],0))
            best=min(best,table,lo[0]-m.back,lo[1]-m.side)
        return best

    def next(self, pos, scan, rear):
        m=self.map
        m.update(scan,rear,pos)
        # Center the robot in the measured corridors, then dock relative to the visually fitted rim.
        objectives=[(0,(m.edge_x+m.back)/2),(2,HALF_TURN),(1,(m.edge_y+m.side)/2),
                    (2,0.),(0,self.dock[0]),(2,HALF_TURN),(1,self.dock[1])]
        while self.phase<len(objectives):
            axis,goal=objectives[self.phase]; gap=goal-pos[axis]
            if abs(gap)>(1e-8 if axis==2 else .005): break
            self.events.append({"completed":self.names[self.phase],"odom":pos.tolist()})
            self.phase+=1
        if self.phase==len(objectives): return None,"docked"
        proposal=pos.copy()
        proposal[axis]+=np.clip(gap,-(.045 if axis==2 else .025),(.045 if axis==2 else .025))
        direction=np.array([np.cos(pos[2]),np.sin(pos[2])])
        if (proposal[:2]-pos[:2])@direction < -1e-6:
            if len(rear)!=2: return None,"rear coverage lost"
            if min(v for v,_ in rear)<.12: return None,"rear proximity stop"
        # Check both the step and the remainder of a turn against measured planes.
        sweep=proposal.copy()
        if axis==2: sweep[axis]=goal
        n=max(2,int(np.ceil(abs(sweep[axis]-pos[axis])/(.055 if axis==2 else .012))))
        margin=min(self.clearance(pos+t*(sweep-pos)) for t in np.linspace(0,1,n+1))
        if margin < BUFFER:
            self.events.append({"blocked":self.names[self.phase],"odom":pos.tolist(),"margin_m":margin})
            return None,"insufficient observed clearance"
        self.trace.append({"phase":self.phase,"odom":pos.tolist(),"min_predicted_m":margin,
                           "back_wall":m.back,"side_wall":m.side,"short_edge":m.edge_x,"long_edge":m.edge_y,
                           "rear_ranges":[v for v,_ in rear]})
        return proposal,self.names[self.phase]


def main(args):
    out=args.output; out.mkdir(exist_ok=False)
    geom=json.loads(args.geometry.read_text())
    # Test harness perturbations are applied to the simulator only.
    for obj in geom["objects"]:
        if obj["name"]=="_PouringTabletop_LeftWall": obj["position"][0]+=args.wall_shift[0]
        if obj["name"]=="_PouringTabletop_FrontWall": obj["position"][1]+=args.wall_shift[1]
        if obj["name"]=="_PouringTabletop_Table":
            # Extend only the near long edge; grasp, trays and robot stay in place.
            obj["position"][1]-=args.extend_table/2
            obj["size"][1]+=args.extend_table
    with np.load(args.grasp) as f: initial=f["qpos"][-1].copy()
    sim=Rollout(geom,out,.4,sensor_noise=SensorNoise.from_args(args))
    try:
        c=RecordingCarry(sim,initial,require_inner_pad=True)
        origin=c.base[:2].copy()
        raised=c.d.qpos[c.control].copy(); raised[0]+=.15
        c.joints(raised,"Raise bottle")
        sensors=Sensors(sim,origin)
        height,rim,count=sensors.vision()
        scan,rear=sensors.scan()
        chart=LocalMap(scan,rear,height)
        own=geometry_profile(c,origin)
        nav=Navigator(chart,own,rim,c.d.xpos[sim.target,:2]-origin)
        print('initial observations',vars(chart),'rim',rim,flush=True)
        poses=np.zeros(3); timings=[]; reason=None
        for cycle in range(500):
            t0=time.monotonic()
            cloud,rear=sensors.scan(drop_rear=args.drop_rear and cycle>=3)
            step,reason=nav.next(poses,cloud,rear)
            timings.append((time.monotonic()-t0)*1000)
            if step is None: break
            c.drive(np.r_[origin+step[:2],step[2]],reason)
            # Ideal encoder odometry in this kinematic trial.
            poses=step.copy()
        else: raise RuntimeError("instruction budget exceeded")
        if reason=="docked":
            _,rim,count=sensors.vision()
            target=rim+np.r_[origin,0.]
            c.align(np.r_[target[:2],c.d.xpos[sim.target,2]])
            c.align(target+[0,0,sim.model.geom("BlueBottle").size[1]+.05])
        trace=c.samples.copy()
        # Evaluation uses true scene geometry for the first time to score the run.
        c.set_base(trace[0][1]); audit=Carry(sim,initial,require_inner_pad=True)
        for stage,base,q,_ in trace[1:]:
            audit.set_base(base);audit.d.qpos[:]=q;mujoco.mj_forward(audit.m,audit.d)
            audit.record(stage)
        walls=[i for i in range(audit.m.ngeom) if 'MeasuringCylinder_Wall_' in audit.m.geom(i).name]
        truth=audit.d.geom_xpos[walls].mean(axis=0)
        truth[2]=max(audit.d.geom_xpos[i,2]+audit.m.geom_size[i,2] for i in walls)
        center=audit.d.xpos[sim.target]
        horizontal=float(np.linalg.norm(center[:2]-truth[:2]))
        bottom=float(center[2]-sim.model.geom("BlueBottle").size[1]-truth[2])
        joints=np.array([sample[2] for sample in trace])
        parked=sim.model.jnt_qposadr[sim.arm_ids[1]+sim.finger_ids[1]]
        min_lift=float(joints[:,sim.lift_pos].min())
        right_held=bool(np.all(joints[:,parked]==initial[parked]))
        if min_lift<.33 or not right_held:
            raise ValueError("Lift or parked-arm constraint violated")
        passed=reason=="docked" and horizontal<.005 and abs(bottom-.05)<.005 and audit.max_tilt<1.
        report={"passed":passed,"stop":reason,"events":nav.events,"cycles":len(timings),"audited_samples":len(trace),
                "final_odom":poses.tolist(),"true_wall_shift_m":args.wall_shift,"drop_rear":args.drop_rear,
                "table_extension_m":args.extend_table,"min_lift_m":min_lift,"right_arm_held":right_held,
                "max_bottle_tilt_deg":audit.max_tilt,"min_all_robot_table_m":audit.min_robot,
                "map_in_initial_odom":vars(chart),"final_vision_rim_in_odom":rim.tolist(),"rim_pixels":count,
                "horizontal_error_m":horizontal,"bottom_gap_m":bottom,"min_wall_m":audit.min_walls,
                "min_core_table_m":audit.min_core,"pad_ranges":audit.pad_ranges,
                "control_median_ms":float(np.median(timings)),"control_p95_ms":float(np.percentile(timings,95))}
        (out/'report.json').write_text(json.dumps(report,indent=2))
        (out/'decisions.json').write_text(json.dumps(nav.trace))
        np.savez_compressed(out/'trajectory.npz',base=[s[1] for s in trace],qpos=[s[2] for s in trace])
        print(json.dumps(report),flush=True)
        if args.video and passed: render(audit,out,truth)
    finally: sim.renderer.close()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    SensorNoise.add_arguments(p)
    for name in ('geometry','grasp','output'): p.add_argument(name,type=Path)
    p.add_argument('--wall-shift',type=float,nargs=2,default=[0.,0.])
    p.add_argument('--extend-table',type=float,default=0.,help="extend near long table edge towards aisle [m]")
    p.add_argument('--drop-rear',action='store_true')
    p.add_argument('--video',action='store_true')
    main(p.parse_args())
