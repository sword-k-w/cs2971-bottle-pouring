"""Set the rear green bottle aside and regrasp horizontally at one third of its full height."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from camera_survey_carry import set_base
from check_ex001_grasp import GRASP_CENTER_M
from closed_loop_carry import Loop, Stop, TICK, reset
from run_wallx_ex001 import pose
from sim_camera import SensorNoise


class LowSideGrasp(Loop):
    center_tolerance_m = .005
    support_mode = False
    support_name = '_PouringTabletop_Table'
    releasing = False
    staging = None
    low_hold = False

    def video_focus(self):
        if self.staging is not None:
            if self.low_hold:
                return self.carried_center()
            if self.attached is None or self.support_mode:
                return self.staging
        return super().video_focus()

    def tip(self):
        p, orient = pose(self.s.data, self.s.mounts[self.arm])
        return p + orient.apply(GRASP_CENTER_M), orient

    def reach(self, goal, orient, label, *, holding=False, step=.025):
        for _ in range(85):
            tip, current = self.tip()
            center = self.carried_center() if holding else tip
            delta = goal - center
            rotation = (orient * current.inv()).as_rotvec()
            if np.linalg.norm(delta)<.00045 and np.linalg.norm(rotation)<.003:
                return
            next_rot = Rotation.from_rotvec(rotation*min(1.,.12/max(np.linalg.norm(rotation),1e-12))) * current
            target = center + delta*min(1.,step/max(np.linalg.norm(delta),1e-12))
            if holding:
                target += next_rot.apply(GRASP_CENTER_M-self.bottle_in_wrist)
            previous=self.read_q[self.indices[self.arm]]
            self.move_arm(target,next_rot,label)
            if np.max(abs(self.read_q[self.indices[self.arm]]-previous))<1e-8:
                raise Stop(f'{label}: no joint progress toward waypoint')
        raise Stop(f'{label}: waypoint did not converge')

    def support_contacts(self, sim):
        table=sim.model.geom(self.support_name).id
        bottle=sim.model.geom(sim.target_name).id
        return [c for c in sim.data.contact if {c.geom1,c.geom2}=={bottle,table}]

    def validate(self, sim, checks, closing=False):
        if not self.support_mode:
            return super().validate(sim,checks,closing)
        checks.sample()
        fingers, blocked=sim.contacts()
        # Keep every collision check, with one intentional contact for placement:
        # the lower face of the upright target resting on the selected support.
        bottle=sim.model.geom(sim.target_name).id
        half=sim.model.geom_size[bottle,1]
        for c in self.support_contacts(sim):
            bottom=sim.data.geom_xpos[bottle,2]-half
            if c.dist < -.0004 or abs(c.pos[2]-bottom)>.00055 or abs(c.frame[2])<.98:
                raise Stop('Invalid bottle/table support contact')
            blocked.discard(tuple(sim.model.geom(i).name for i in (c.geom1,c.geom2)))
        if blocked or any(fingers[1-self.arm]):
            raise Stop(f'Unexpected collision: {blocked}, {fingers}')
        if self.releasing:
            return False
        contact=fingers[self.arm]
        pads=self.pads.measure(sim.data)
        if self.attached is not None:
            if not self.pads.valid(pads):
                raise Stop('Lost inner-pad grasp')
            if self.low_hold:
                self.check_low_contacts(sim,record=False)
        elif closing and len(contact)==2:
            if not self.pads.valid(pads):
                raise Stop('Regrasp outside the inner pads')
            return True
        elif contact and not closing:
            raise Stop('Unexpected contact before the low regrasp')
        return False

    def choose_table_patch(self):
        # Use the current noisy head cloud for coverage, height and obstacle evidence.
        # Test both the low grasp and its overhead entry on the separate IK model.
        sim=self.s
        half=sim.model.geom(sim.target_name).size[1]
        _,xyz=self.cloud
        for yoff in (.14,.10,.06,0.,-.05):
            for inset in (.050,.047,.060,.072,.09,.115):
                xy=np.array([self.chart.edge_x+inset,self.aim[1]+yoff])
                near=np.linalg.norm(xyz[:,:,:2]-xy,axis=2)<.056
                plane=near & (abs(xyz[:,:,2]-self.height)<.007)
                patch=xyz[plane]
                if len(patch)<45 or np.count_nonzero(near & (xyz[:,:,2]>self.height+.018))>=6:
                    continue
                angle=np.arctan2(patch[:,1]-xy[1],patch[:,0]-xy[0])
                if np.min(np.histogram(angle,bins=np.linspace(-np.pi,np.pi,9))[0])<2:
                    continue
                h=float(np.median(patch[:,2]))
                stage=np.r_[xy,h+half]
                goal=np.r_[xy,h+self.grasp_height_m]
                for yaw in (-30,75,-15,60,0,30,-60):
                    orientation=Rotation.from_euler('z',yaw,degrees=True)
                    t=self.test
                    q=self.read_q.copy()
                    q[t.target_free:t.target_free+3]=stage
                    q[t.target_free+3:t.target_free+7]=[1,0,0,0]
                    self.joint_grip(q,self.arm,.76)
                    seed=q[self.indices[self.arm]]
                    try:
                        for dz in (.16,.08,0.):
                            t.data.qpos[:]=q
                            set_base(t,self.base)
                            seed=self.ik(self.arm,goal+[0,0,dz],orientation,seed)
                            q[self.indices[self.arm]]=seed
                            t.data.qpos[:]=q
                            set_base(t,self.base)
                            pos,actual=pose(t.data,t.mounts[self.arm])
                            if (np.linalg.norm(pos+actual.apply(GRASP_CENTER_M)-(goal+[0,0,dz]))>.0004
                                    or (orientation.inv()*actual).magnitude()>.0025):
                                raise ValueError('Level grasp pose not reached')
                            self.safety.sample()
                            fingers,bad=t.contacts()
                            bad={pair for pair in bad if set(pair)!={sim.target_name,'_PouringTabletop_Table'}}
                            if bad or any(fingers):raise ValueError('Staging approach obstructed')
                            if dz==0.:
                                table=t.model.geom('_PouringTabletop_Table').id
                                hand=[i for i in range(t.model.ngeom)
                                      if f'robot_{self.active}_arm_gripper' in t.model.geom(i).name]
                                clearance=min(mujoco.mj_geomDistance(t.model,t.data,table,i,.10,None) for i in hand)
                                if clearance<.002:raise ValueError('Insufficient hand clearance above table')
                    except ValueError:
                        continue
                    self.report['staging_patch']=dict(xy_m=xy.tolist(),measured_surface_z_m=h,
                              supporting_pixels=len(patch),low_yaw_deg=yaw,requested_height_m=self.grasp_height_m,
                              predicted_hand_table_gap_m=float(clearance))
                    return stage,orientation
        raise Stop('No measured empty tabletop patch with a reachable horizontal regrasp')

    def check_low_contacts(self, sim, *, record):
        geom=sim.model.geom(sim.target_name).id
        axis=sim.data.geom_xmat[geom].reshape(3,3)[:,2]
        half=sim.model.geom_size[geom,1]
        frame=sim.data.xmat[sim.mounts[self.arm]].reshape(3,3)
        angles=np.rad2deg(np.arcsin(np.clip(abs(axis@frame[:,:2]),0,1)))
        heights={'left':[],'right':[]}
        for c in sim.data.contact:
            if c.dist>=-1e-6 or geom not in (c.geom1,c.geom2):continue
            jaw=c.geom2 if c.geom1==geom else c.geom1
            if jaw in self.pads.jaw_geoms:
                side=self.pads.jaw_geoms[jaw][0]
                heights[side].append(float((c.pos-sim.data.geom_xpos[geom])@axis+half))
        if max(angles)>3 or not all(heights.values()):
            raise Stop(f'Horizontal bilateral grasp not verified: {angles}, {heights}')
        centers={side:(min(z)+max(z))/2 for side,z in heights.items()}
        if any(abs(center-self.grasp_height_m)>self.center_tolerance_m for center in centers.values()):
            raise Stop(f'Jaw contact center missed the one-third height: {centers}')
        if record:
            self.report['low_grasp']=dict(time_s=self.tick*TICK,heights_above_bottom_m=heights,
                  contact_band_midpoints_m=centers,bottle_height_m=self.bottle_height_m,
                  target_height_m=self.grasp_height_m,center_tolerance_m=self.center_tolerance_m,
                  finger_to_mouth_plane_deg=float(angles[0]),closing_axis_to_mouth_plane_deg=float(angles[1]),
                  body_height_m=float(2*half),pad_contacts=self.pads.measure(sim.data))

    def place_and_release(self, center, orientation, support_name, label):
        self.support_name=support_name
        self.reach(center+[0,0,.004],orientation,label,holding=True,step=.014)
        self.support_mode=True
        for _ in range(60):
            if any(c.dist<=1e-6 for c in self.support_contacts(self.s)):
                break
            tip,orient=self.tip()
            self.move_arm(tip+[0,0,-.00022],orient,'Touch down on support')
        else:raise Stop('No support contact before release')
        contact=float(min(c.dist for c in self.support_contacts(self.s)))
        self.attached=None
        self.low_hold=False
        self.releasing=True
        fixed=self.s.data.qpos[self.s.target_free:self.s.target_free+7].copy()
        q=self.read_q.copy(); self.joint_grip(q,self.arm,.76)
        self.send('Open gripper on supported bottle',q=q)
        if any(self.s.contacts()[0]):raise Stop('Jaws did not release the bottle')
        self.releasing=False
        tip,orient=self.tip()
        self.reach(tip+[0,0,.16],orient,'Withdraw open gripper')
        if not np.array_equal(fixed,self.s.data.qpos[self.s.target_free:self.s.target_free+7]):
            raise Stop('Bottle moved after release')
        return contact

    def carry(self):
        s=self.s
        body=s.model.geom(s.target_name)
        neck=s.model.geom(s.target_name+'_Cap')
        bottom=body.pos[2]-body.size[1]
        self.bottle_height_m=float(neck.pos[2]+neck.size[1]-bottom)
        self.grasp_height_m=self.bottle_height_m/3
        self.report['first_grasp_time_s']=self.report['grasp_time_s']
        self.look(self.target_yaw,30,'Inspect open table surface')
        self.staging,low_orientation=self.choose_table_patch()
        print('STAGING',self.report['staging_patch'],flush=True)
        _,high_orientation=self.tip()
        above=self.staging.copy()
        above[2]=self.carried_center()[2]
        self.reach(above,high_orientation,'Move green bottle aside',holding=True)
        self.report['placement_contact_m']=self.place_and_release(
            self.staging,high_orientation,'_PouringTabletop_Table','Lower onto bare table')
        rel=self.staging[:2]-self.base[:2]
        yaw=np.rad2deg(np.arctan2(rel[1],rel[0])-self.base[2])
        for pitch in (25,35,16):
            self.look(yaw,pitch,'Locate staged green bottle')
            if self.locate(initial=True) and np.linalg.norm(self.aim-self.staging)<.016:
                break
        else:raise Stop('Staged bottle not reacquired in RGB-D')
        self.report['staged_rgbd_center_m']=self.aim.tolist()
        # Replan to a high open-hand waypoint, then keep the hand level on descent.
        half=float(s.model.geom(s.target_name).size[1])
        goal=self.aim+[0,0,self.grasp_height_m-half]
        self.reach(goal+[0,0,.17],low_orientation,'Level open gripper')
        self.reach(goal,low_orientation,'Lower level gripper',step=.012)
        for _ in range(40):
            finger=s.finger_ids[self.arm][0]
            width=self.read_q[self.grips[self.arm][0]]/s.model.jnt_range[finger,1]
            if width<.12:raise Stop('No low bilateral contact')
            q=self.read_q.copy();self.joint_grip(q,self.arm,width-.025)
            self.send('Close at one-third height',q=q,closing=True)
            if self.pads.valid(self.pads.measure(s.data)):break
        else:raise Stop('Low closure failed')
        self.check_low_contacts(s,record=True)
        pos,orient=pose(s.data,s.mounts[self.arm])
        actual,bottle_rot=pose(s.data,s.target)
        self.attached=(orient.inv().apply(actual-pos),orient.inv()*bottle_rot)
        self.bottle_in_wrist=orient.inv().apply(self.aim-pos)
        self.low_hold=True
        initial_z=actual[2]
        self.reach(self.carried_center()+[0,0,.10],low_orientation,'Lift with level gripper',holding=True,step=.018)
        for _ in range(2):self.send('Hold low side grasp',q=self.read_q.copy())
        lift=float(s.data.xpos[s.target,2]-initial_z)
        self.report['low_lift_m']=lift
        self.report['hold_s']=1.
        if lift<.09:raise Stop('Low lift below required height')


def main(episode_type=LowSideGrasp):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('geometry',type=Path)
    parser.add_argument('output',type=Path)
    SensorNoise.add_arguments(parser)
    args=parser.parse_args()
    args.output.mkdir()
    seed=48462985487524
    sim,base,rejected=reset(json.loads(args.geometry.read_text()),args.output,
                            np.random.default_rng(seed),sensor_noise=SensorNoise.from_args(args))
    try:
        if sim.target_name!='GreenBottle':raise RuntimeError('Rear target reset changed')
        loop=episode_type(sim,base,args.output,seed,rejected)
        try:loop.run()
        except (Stop,ValueError) as exc:loop.finish(str(exc))
        else:loop.finish(None)
    finally:sim.renderer.close()


if __name__=='__main__':
    main()
