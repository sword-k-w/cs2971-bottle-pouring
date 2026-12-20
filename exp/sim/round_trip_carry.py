"""Carry the bottle to the cylinder and navigate back using fresh RGB-D at every command."""
import numpy as np
from scipy.spatial.transform import Rotation

from check_ex001_grasp import GRASP_CENTER_M
from closed_loop_carry import Loop, Stop, TICK, rot
from low_side_grasp import LowSideGrasp, main
from run_wallx_ex001 import pose


class RoundTrip(LowSideGrasp):
    route = None
    returning = False
    in_transit = False

    def run(self):
        # Used only to score the final pose. The controller returns to the slot
        # registered by head RGB-D during the first grasp.
        self.initial_bottle=self.s.data.xpos[self.s.target].copy()
        super().run()

    def video_focus(self):
        if self.in_transit:
            if self.stage in ('Align above rim','Lower above rim','Hold above cylinder'):
                return self.rim
            if self.stage.startswith('Release at') or self.stage=='Bottle restored':
                return self.return_slot
            return None
        return super().video_focus()

    def drive(self,goal,label):
        # Remember geometric waypoints from this run. The return controller checks
        # its current map and advances toward each waypoint with fresh observations.
        previous=self.base.copy()
        super().drive(goal,label)
        if self.route is not None and label!='Survey transport corridor' and not self.returning:
            if np.linalg.norm(previous-self.base)>1e-5:
                self.route.append(previous)

    def stow_bottle(self):
        center=self.carried_center()
        _,original=self.tip()
        side=1 if self.arm==0 else -1
        for forward,lateral in ((.49,.35),(.46,.32),(.49,.39),(.50,.42),(.52,.44),(.46,.27),(.42,.23)):
            target=np.r_[self.base[:2]+rot(self.base[2])@np.array([forward,side*lateral]),center[2]]
            for yaw in (-20,0,25,45,-45,65):
                orientation=Rotation.from_euler('z',self.base[2]+side*np.deg2rad(yaw))
                try:
                    waypoints=self.stow_waypoints(center,target,original,orientation)
                except (ValueError,Stop) as exc:
                    print('STOW candidate',forward,lateral,yaw,str(exc),flush=True)
                    continue
                for point,attitude in waypoints:
                    self.reach(point,attitude,'Retract held bottle',holding=True)
                self.transport_q=self.read_q[self.indices[self.arm]].copy()
                self.report['transport_posture']=dict(forward_m=forward,lateral_m=side*lateral,wrist_yaw_deg=side*yaw)
                return
        raise Stop('No collision-free level transport posture and survey arc')

    def survey_transport_corridor(self):
        # The side grip has a larger swept radius. Survey the required approach
        # arc with the neck and chassis, preserving observed-floor checks for each drive.
        for offset in (-40,-85,-45,0):
            self.look(0,35,'Inspect outbound floor')
            self.drive(np.r_[self.base[:2],self.heading+np.deg2rad(offset)],'Survey transport corridor')
            for yaw in (-85,0,85):
                self.look(yaw,35,'Inspect transport corridor')

    def stow_waypoints(self,start,goal,initial,desired):
        # Test IK and swept elbow/payload clearance on a separate model.
        # The live arm stays still while candidate transport postures are evaluated.
        q=self.read_q.copy();idx=self.indices[self.arm]
        rv=(desired*initial.inv()).as_rotvec()
        segments=max(1,int(np.ceil(max(np.linalg.norm(goal-start)/.025,np.linalg.norm(rv)/.12))))
        waypoints=[]
        for u in np.linspace(0,1,segments+1)[1:]:
            self.forward(self.test,self.base,q)
            orientation=Rotation.from_rotvec(u*rv)*initial
            point=start+u*(goal-start)
            tip=point+orientation.apply(GRASP_CENTER_M-self.bottle_in_wrist)
            next_q=q.copy();next_q[idx]=self.ik(self.arm,tip,orientation,q[idx])
            for a in (.25,.5,.75,1.):
                self.forward(self.test,self.base,q+a*(next_q-q))
                self.validate(self.test,self.safety)
            p,r=pose(self.test.data,self.test.mounts[self.arm])
            if np.linalg.norm(p+r.apply(GRASP_CENTER_M)-tip)>.0004 or (r.inv()*orientation).magnitude()>.0025:
                raise Stop('Stow waypoint outside IK tolerance')
            q=next_q
            waypoints.append((point,orientation))
        for yaw in np.linspace(self.heading-np.deg2rad(85),max(self.heading,self.base[2]),30):
            self.forward(self.test,np.r_[self.base[:2],yaw],q)
            self.validate(self.test,self.safety)
        return waypoints

    def go_to_joints(self, indices, goal, label):
        for _ in range(80):
            delta=goal-self.read_q[indices]
            if np.max(abs(delta))<1e-6:return
            q=self.read_q.copy()
            q[indices]+=delta*min(1.,.18/max(abs(delta)),.025/max(abs(goal[0]-q[indices[0]]),1e-9))
            self.send(label,q=q)
        raise Stop(f'{label}: joint target not reached')

    def carry(self):
        self.return_slot=self.aim.copy()
        self.station=self.base.copy()
        super().carry()
        self.in_transit=True
        self.route=[]
        self.find_rim()
        # Raise the upright payload above the cylinder before any base translation.
        _,orient=self.tip()
        goal=self.carried_center()
        goal[2]=max(goal[2],self.rim[2]+self.s.model.geom(self.s.target_name).size[1]+.075)
        self.reach(goal,orient,'Raise for cylinder transit',holding=True)
        self.transport_and_return()

    def transport_and_return(self):
        travel_z=self.carried_center()[2]
        Loop.carry(self)
        self.report['arrival_s']=self.tick*TICK
        self.send('Hold above cylinder',q=self.read_q.copy())
        self.send('Hold above cylinder',q=self.read_q.copy())
        self.returning=True
        self.report['return_start_s']=self.tick*TICK
        # First lift away from the opening; then return the arm to its observed
        # transport posture while the chassis remains at the docking station.
        _,orient=self.tip()
        clear=self.carried_center()
        clear[2]=max(clear[2]+.035,travel_z)
        self.reach(clear,orient,'Lift clear of cylinder',holding=True)
        self.go_to_joints(self.indices[self.arm],self.transport_q,'Retract for return')
        for waypoint in reversed(self.route):
            self.drive(waypoint,'Return along observed passage')
        station=self.station.copy()
        station[2]=self.base[2]+np.arctan2(np.sin(station[2]-self.base[2]),np.cos(station[2]-self.base[2]))
        self.drive(station,'Face original tray')
        self.report['station_return_s']=self.tick*TICK
        self.finish_return()

    def finish_return(self):
        s=self.s
        # The low grasp has too little clearance for the raised tray sides.
        # Set down on the observed staging patch, then approach the slot from above.
        _,level=self.tip()
        overhead=self.staging.copy()
        overhead[2]=self.carried_center()[2]
        self.reach(overhead,level,'Align above staging patch',holding=True)
        self.report['return_stage_support_m']=self.place_and_release(
            self.staging,level,'_PouringTabletop_Table','Lower onto staging patch')
        rel=self.staging[:2]-self.base[:2]
        yaw=np.rad2deg(np.arctan2(rel[1],rel[0])-self.base[2])
        yaw=(yaw+180)%360-180
        for pitch in (25,35,16):
            self.look(yaw,pitch,'Observe bottle for tray return')
            if self.locate(initial=True) and np.linalg.norm(self.aim-self.staging)<.016:
                break
        else:raise Stop('Staged bottle unavailable for tray return')
        top_grip=self.aim+[0,0,self.z_offset]
        self.reach(top_grip+[0,0,.14],self.orientation,'Approach for tray return')
        self.reach(top_grip,self.orientation,'Lower for tray return',step=.012)
        self.close_observed_gripper('Close for tray return')
        # Preserve both earlier grasp records when the standard lift logs this grasp.
        first={k:self.report[k] for k in ('grasp_time_s','grasp_estimate_m','pad_contacts_at_grasp','raised_estimate_m')}
        self.lift_grasped_bottle()
        self.report['tray_return_grasp']={k:self.report[k] for k in first}
        self.report.update(first)
        _,high=self.tip()
        above=self.return_slot.copy()
        above[2]=self.carried_center()[2]
        self.reach(above,high,'Move above original tray slot',holding=True)
        self.report['tray_support_contact_m']=self.place_and_release(
            self.return_slot,high,'_PouringTabletop_TrayA_Floor','Release at original slot')
        self.send('Bottle restored',q=self.read_q.copy())
        self.report['bottle_restored_s']=self.tick*TICK
        robot=np.r_[self.indices[self.arm],self.grips[self.arm],s.head]
        self.go_to_joints(robot,self.home[robot],'Park arm, lift and head')
        start=self.start.copy()
        start[2]=self.base[2]+np.arctan2(np.sin(start[2]-self.base[2]),np.cos(start[2]-self.base[2]))
        self.drive(start,'Return base to start')
        self.send('Home and released',q=self.read_q.copy())
        self.send('Home and released',q=self.read_q.copy())
        self.report['base_return_error_m']=float(np.linalg.norm(self.base[:2]-self.start[:2]))
        yaw_error=np.rad2deg(np.arctan2(np.sin(self.base[2]-self.start[2]),np.cos(self.base[2]-self.start[2])))
        arm_errors={arm:float(np.max(abs(self.read_q[self.indices[i][1:]]-self.home[self.indices[i][1:]])))
                    for i,arm in enumerate(s.arms)}
        final=s.data.xpos[s.target].copy()
        upright=np.rad2deg(np.arccos(np.clip(s.data.xmat[s.target].reshape(3,3)[2,2],-1,1)))
        xy_error=float(np.linalg.norm(final[:2]-self.initial_bottle[:2]))
        dz=float(final[2]-self.initial_bottle[2])
        supported=any(c.dist<=1e-6 for c in self.support_contacts(s))
        released=self.attached is None and not any(s.contacts()[0])
        self.report['home_result']=dict(time_s=self.tick*TICK,base_yaw_error_deg=float(yaw_error),
                arm_joint_max_error_rad=arm_errors,lift_error_m=float(self.read_q[s.lift_pos]-self.home[s.lift_pos]),
                target_xy_error_m=xy_error,target_z_error_m=dz,target_upright_deg=float(upright),
                opening_error_m=float(np.max(abs(self.read_q[self.grips]-self.home[self.grips]))),
                supported=bool(supported),released=bool(released))
        if (not supported or not released or xy_error>.005 or abs(dz)>.002 or upright>2.
                or self.report['base_return_error_m']>.005 or abs(yaw_error)>.25
                or max(arm_errors.values())>.002 or np.max(abs(self.read_q[robot]-self.home[robot]))>.002):
            raise Stop('Final bottle, base or arm position outside home tolerance')


if __name__=='__main__':
    main(RoundTrip)
