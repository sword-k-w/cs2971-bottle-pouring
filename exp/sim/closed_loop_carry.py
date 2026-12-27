"""Single forward-only RGB-D episode in the two-wall pouring scene."""
import argparse
import copy
import hashlib
import json
import secrets
from pathlib import Path
from types import SimpleNamespace

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from camera_survey_carry import (ArmChecks, FloorMap, N, STEP, bottle_pixels, head_cloud,
                                 observe_bottle, set_base)
from sim_camera import SensorNoise, image_from
from check_ex001_grasp import GRASP_CENTER_M, InnerPadContacts
from run_wallx_ex001 import CAMERAS, Rollout, pose
from sensor_navigation import RecordingCarry, Sensors, geometry_profile, line_mode, rot

REFERENCE = np.array([-1., .06, 0.])
START_HALF_EXTENT_M = np.array([.20, .30])  # x forward, y left at reset
COLORS = ('RedBottle', 'BlueBottle', 'GreenBottle', 'YellowBottle')
TICK = .025
HORIZON = .5
TICKS = round(HORIZON / TICK)
PARK = [.0723, .1154, -.4387, -.1021, -.2639, .2063]


class Stop(Exception):
    """A recorded controller stop without changing the last accepted live state."""


def reset(geometry, out, rng, sensor_noise=None):
    color = str(rng.choice(COLORS))
    # Build the model away from the table, then place the fixed parking posture
    # at sampled poses. No commands or camera observations have been issued yet.
    s = Rollout(geometry, out, initial_base=(-1.15, 0., 0.), target_name=color, sensor_noise=sensor_noise)
    for joints in s.arm_ids:
        s.data.qpos[s.model.jnt_qposadr[joints]] = PARK
    for i in range(s.model.ngeom):
        s.model.geom_group[i] = int(s.model.geom(i).name.startswith('robot_'))
    rejected = []
    for _ in range(1000):
        b = REFERENCE + np.r_[rng.uniform(-START_HALF_EXTENT_M, START_HALF_EXTENT_M), 0.]
        set_base(s, b)
        fingers, blocked = s.contacts()
        if not blocked and not any(fingers):
            ArmChecks(s).sample()
            return s, b, rejected
        rejected.append(b.tolist())
    raise ValueError('No collision-free initial pose sampled')


class Loop:
    def __init__(self, s, station, out, seed, rejected):
        self.s, self.out, self.base = s, out, station.copy()
        self.start = station.copy()
        self.test = copy.copy(s)
        self.test.model = copy.copy(s.model)
        self.test.data = mujoco.MjData(self.test.model)
        self.test.data.qpos[:] = s.data.qpos
        set_base(self.test, station)
        self.checks, self.safety = ArmChecks(s), ArmChecks(self.test)
        self.checks.sample()
        self.arm = None
        self.active = 'undecided'
        self.home = s.data.qpos.copy()
        self.grips = [s.model.jnt_qposadr[js] for js in s.finger_ids]
        self.indices = [np.r_[s.lift_pos, s.model.jnt_qposadr[js]] for js in s.arm_ids]
        shape = RecordingCarry(s, self.home)
        profile = geometry_profile(shape, station[:2])
        hull = ConvexHull(np.vstack([xy for z,xy in profile if z < .29]))
        self.grid = FloorMap(hull)
        self.grid.mark_base(station)
        self.chart = None
        self.tick = self.obs_id = self.last_action_obs = 0
        self.aim = self.rim = self.attached = self.bottle_in_wrist = None
        self.last_seen = 0
        self.stage = 'Random reset'
        self.log = (out/'cycles.jsonl').open('x', buffering=1)
        self.video = imageio.get_writer(out/'execution.mp4', fps=8, codec='libx264',
                                        ffmpeg_params=['-crf','17'], ffmpeg_log_level='error', macro_block_size=1)
        self.camera = mujoco.MjvCamera()
        self.camera.azimuth, self.camera.elevation = 228, -38
        try:
            self.font = ImageFont.truetype('DejaVuSans.ttf',22)
        except OSError:
            try:
                self.font = ImageFont.load_default(size=22)
            except TypeError:
                self.font = ImageFont.load_default()
        self.report = dict(sensor_noise=s.sensor_noise.settings(), seed=seed, target=s.target_name, reference=REFERENCE.tolist(),
                           start_half_extent_xy_m=START_HALF_EXTENT_M.tolist(),
                           initial_base=station.tolist(), rejected_initial_poses=rejected,
                           substep_s=TICK, horizon_s=HORIZON, arm_candidates=[], grasp_station_checks=[], actions=0,
                           max_chunk_s=0., min_lift_m=float(s.data.qpos[s.lift_pos]),
                           max_idle_change=0., bilateral_samples=0, stages={})
        self.observe()

    def observe(self):
        if self.obs_id and self.observed_tick == self.tick:
            return
        self.obs_id += 1
        self.observed_tick = self.tick
        self.head_rgb = image_from(self.s,CAMERAS[0],frame=self.tick)
        self.head_depth = image_from(self.s,CAMERAS[0],True,frame=self.tick)
        self.cloud = head_cloud(self.s, remove_self=True, exposure=(self.head_rgb,self.head_depth))
        self.rgbd_digest = hashlib.sha256(self.cloud[0][::8,::8].tobytes() +
                                          self.cloud[1][::8,::8].astype('float32').tobytes()).hexdigest()
        self.grid.update(self.s, self.base, self.cloud)
        if self.chart is not None:
            for buf in (self.grid.high,self.grid.flat,self.grid.low_faces,self.grid.bottle_points):
                buf.pop()
        self.wrist_rgb = [image_from(self.s,cam,frame=self.tick) for cam in CAMERAS[1:]]
        self.wrist_masks = [bottle_pixels(rgb,self.s.target_name) for rgb in self.wrist_rgb]
        self.wrist_pixels = [int(mask.sum()) for mask in self.wrist_masks]
        # Reserve black for missing values. Both depth displays use a fixed metric scale.
        valid = np.isfinite(self.head_depth) & (self.head_depth>0)
        self.missing_depth_percent = 100 * (1-valid.mean())
        near_fraction = 1-np.clip((self.head_depth-.15)/2.7,0,1)
        gray = np.where(valid,32+223*near_fraction,0).astype(np.uint8)
        self.depth_tile = Image.fromarray(gray)
        self.filtered_depth_tile = Image.fromarray(np.where(np.isfinite(self.cloud[1][:,:,2]),gray,0))
        self.read_q = self.s.data.qpos.copy()
        self.visual_source = 'head RGB-D / encoders'

    def label(self, label):
        if label!=self.stage:
            print(f'{self.tick*TICK:.2f}s {label}',flush=True)
        self.stage = label
        self.report['stages'].setdefault(label, self.tick*TICK)

    def video_focus(self):
        if self.stage in ('Align above rim','Lower above rim','Complete'):
            return self.rim
        if self.stage in ('Approach', 'Lower to bottle', 'Close gripper','Lift bottle'):
            return self.aim
        return None

    def frame(self):
        s = self.s
        focus = self.video_focus()
        self.camera.lookat[:] = np.array([-.48,-.20,.56]) if focus is None else focus+[0,0,.08]
        self.camera.distance = 3.5 if focus is None else .84
        self.camera.elevation = -38 if focus is None else -17
        overview = image_from(s,self.camera)
        data = np.zeros((N,N,3),dtype=np.uint8)+[31,43,55]
        data[self.grid.swept] = [124,136,171]
        data[self.grid.free] = [108,174,155]
        data[self.grid.blocked] = [232,161,101]
        mp = Image.fromarray(data.astype(np.uint8).transpose(1,0,2)[::-1].copy())
        md = ImageDraw.Draw(mp)
        def pixel(xy):
            x,y=np.asarray(xy)/STEP+N/2
            return (round(x),round(N-1-y))
        for xy,col in [(REFERENCE[:2],'white'),(self.start[:2],'#ec91ed'),(self.base[:2],'yellow')]:
            x,y=pixel(xy);md.ellipse((x-2,y-2,x+2,y+2),fill=col)
        md.line([pixel(self.base[:2]),pixel(self.base[:2]+.20*rot(self.base[2])[:,0])],fill='yellow')
        mp=mp.crop((65,88,173,169))
        canvas=Image.new('RGB',(1920,864),'#15232c');draw=ImageDraw.Draw(canvas)
        draw.text((12,8),f'{self.tick*TICK:06.2f} s   |   {s.target_name}   |   {self.active}   |   {self.stage}',
                  font=self.font,fill='white')
        status='Final observation' if self.stage in ('Complete','Stopped') else 'Policy observation'
        draw.text((844,8),f'{status} #{self.obs_id}   |   sampled {self.observed_tick*TICK:.3f} s'
                  f'   |   noise {s.sensor_noise.scale:g}x, seed {s.sensor_noise.seed}',font=self.font,fill='#91e4cf')
        def pane(x,y,label,im):
            draw.text((x+12,y),label,font=self.font,fill='#d7e5ed')
            canvas.paste(im if isinstance(im,Image.Image) else Image.fromarray(im),(x,y+30))
        pane(0,44,'External view',overview)
        pane(640,44,'Head RGB',self.head_rgb)
        pane(1280,44,'Head depth   |   white: 0.15 m   gray: 2.85 m   black: missing',self.depth_tile)
        pane(640,450,'Left wrist RGB',self.wrist_rgb[0])
        pane(1280,450,'Right wrist RGB',self.wrist_rgb[1])
        pane(0,450,'Floor map',mp.resize((250,188),Image.Resampling.NEAREST))
        pane(258,450,'Depth after robot masking',self.filtered_depth_tile.resize((380,214),Image.Resampling.NEAREST))
        draw.text((12,743),f'Head depth missing    {self.missing_depth_percent:.2f}%',font=self.font,fill='#d7e5ed')
        draw.text((12,781),f'Wrist target pixels       L {self.wrist_pixels[0]}    R {self.wrist_pixels[1]}',
                  font=self.font,fill='#d7e5ed')
        self.last_frame=np.asarray(canvas)
        self.video.append_data(self.last_frame)

    def joint_grip(self, q, arm, opening):
        ids=self.s.finger_ids[arm]
        maximum=self.s.model.jnt_range[ids,[1,0]]
        q[self.grips[arm]]=maximum*opening

    def forward(self, sim, b, q):
        sim.data.qpos[:]=q
        set_base(sim,b)
        if self.attached is not None:
            pos,R=pose(sim.data,sim.mounts[self.arm]); off,ori=self.attached
            j=sim.target_free
            sim.data.qpos[j:j+3]=pos+R.apply(off)
            sim.data.qpos[j+3:j+7]=np.roll((R*ori).as_quat(),1)
            mujoco.mj_forward(sim.model,sim.data)

    def validate(self, sim, checks, closing=False):
        checks.sample()
        f,bad=sim.contacts()
        if bad or any(f[i] for i in range(2) if i!=self.arm):
            raise Stop(f'Collision guard: {bad}, {f}')
        if self.arm is None: return False
        contact=f[self.arm]
        if self.attached is not None:
            if len(contact)!=2 or not self.pads.valid(self.pads.measure(sim.data)):
                raise Stop('Lost bilateral inner-pad contact')
        elif contact and not closing:
            raise Stop('Unexpected contact before closure')
        elif closing and len(contact)==2:
            if not self.pads.valid(self.pads.measure(sim.data)):
                raise Stop('Contact outside the inner pads')
            return True
        return False

    def send(self, label, *, base=None, q=None, closing=False, ticks=TICKS):
        if not 1 <= ticks <= TICKS:
            raise ValueError('Command duration outside the control horizon')
        self.label(label)
        if self.observed_tick!=self.tick or self.last_action_obs==self.obs_id:
            raise RuntimeError('Command lacks a new observation')
        self.last_action_obs=self.obs_id
        start=self.base.copy(); initial=self.read_q.copy()
        goal=initial if q is None else q
        end=start if base is None else base
        if abs((end-start)[:2] @ rot(start[2])[:,1])>1e-7:
            raise Stop('Differential drive cannot translate sideways')
        idle = self.checks.idle_indices
        if len(idle) and not np.array_equal(goal[idle],self.home[idle]):
            raise Stop('Idle-arm goal changed')
        # Only validate the proposed half-second on the independent geometry model.
        # Candidate states never go into the live MjData or the recording.
        steps=[]
        for i in range(1,ticks+1):
            u=i/ticks; b=start+u*(end-start); v=initial+u*(goal-initial)
            self.forward(self.test,b,v)
            touched=self.validate(self.test,self.safety,closing)
            steps.append((b,v))
            if touched: break
        old_tick=self.tick
        obs_number=self.obs_id
        if self.tick%5==0:self.frame()
        for b,v in steps:
            self.forward(self.s,b,v)
            self.base=b.copy()
            self.validate(self.s,self.checks,closing)
            if base is not None:self.grid.mark_base(b)
            self.tick+=1; self.s.data.time=self.tick*TICK
            self.report['min_lift_m']=min(self.report['min_lift_m'],float(v[self.s.lift_pos]))
            if len(idle):
                self.report['max_idle_change']=max(self.report['max_idle_change'],float(np.max(abs(v[idle]-self.home[idle]))))
            if self.attached is not None:self.report['bilateral_samples']+=1
            # At a command boundary, record after the next observation and stage are known.
            if self.tick%5==0 and self.tick<old_tick+len(steps):self.frame()
        dt=(self.tick-old_tick)*TICK
        self.report['actions']+=1
        self.report['max_chunk_s']=max(self.report['max_chunk_s'],dt)
        self.log.write(json.dumps(dict(observation=obs_number,observed_at=old_tick*TICK,
                    start=old_tick*TICK,end=self.tick*TICK,stage=label,arm=self.active,
                    observed_base=start.tolist(),base=self.base.tolist(),rgbd_sha256=self.rgbd_digest,
                    observed_lift=float(initial[self.s.lift_pos]),wrist_target_pixels=self.wrist_pixels,
                    observed_arms=[initial[ix[1:]].tolist() for ix in self.indices],
                    executed_arms=[self.s.data.qpos[ix[1:]].tolist() for ix in self.indices],
                    executed_fingers=[self.s.data.qpos[ix].tolist() for ix in self.grips],
                    visual_source=self.visual_source,goal_q=goal[self.indices[self.arm]].tolist() if self.arm is not None else None,
                    latest_bottle=None if self.aim is None else self.aim.tolist(),
                    latest_rim=None if self.rim is None else self.rim.tolist()))+'\n')
        self.observe()

    def look(self, yaw, pitch, label='Look'):
        s=self.s
        goal=np.clip(np.deg2rad([yaw,pitch]),*s.model.jnt_range[s.head_ids].T)
        while True:
            q=self.read_q.copy(); delta=goal-q[s.head]
            if max(abs(delta))<1e-5:return
            q[s.head]+=delta*min(1.,.75/max(abs(delta)))
            self.send(label,q=q)

    def locate(self, initial=False):
        s=self.s
        top=self.height
        try:
            if initial:
                self.aim=observe_bottle(s,self.grid,top,grasp_height=True,observation=self.cloud)
            else:
                xy=observe_bottle(s,self.grid,top,observation=self.cloud)
                if np.linalg.norm(xy-self.aim[:2])>.025:
                    raise ValueError('Bottle association changed')
                self.aim[:2]=xy
            self.last_seen=self.tick
            return True
        except ValueError:
            if (not initial and self.arm is not None and self.wrist_pixels[self.arm]>=12
                    and (self.tick-self.last_seen)*TICK<=3.):
                self.visual_source='wrist colour / last registered bottle / encoders'
                return True
            return False

    def measured_rim(self):
        try:
            _,rim,_=Sensors.vision(SimpleNamespace(s=self.s,origin=np.zeros(2)), self.cloud)
            if self.rim is not None and np.linalg.norm(rim-self.rim)>.025:return False
            self.rim=rim
            return True
        except ValueError:
            return False

    def find_rim(self):
        for y,p in [(0,12),(-28,10),(28,10),(0,-5),(-45,0),(45,0),(0,24)]:
            if self.measured_rim():return
            self.look(y,p,'Observe cylinder')
        if not self.measured_rim():raise Stop('Cylinder rim unavailable in head RGB-D')

    def ik(self, arm, target, ori, seed):
        s=self.test; m,d=s.model,s.data; idx=self.indices[arm]
        limits=m.jnt_range[[m.joint('lift_joint').id,*s.arm_ids[arm]]].T
        mount=s.mounts[arm]
        def residual(q):
            d.qpos[idx]=q;mujoco.mj_forward(m,d)
            pos,R=pose(d,mount)
            return np.r_[pos+R.apply(GRASP_CENTER_M)-target,.13*(ori.inv()*R).as_rotvec(),.0003*(q-seed)]
        sol=least_squares(residual,np.clip(seed,*limits),bounds=limits,max_nfev=110)
        err=residual(sol.x)
        if np.linalg.norm(err[:3])>.002 or np.linalg.norm(err[3:6])>.005:
            raise ValueError('IK tolerance')
        return sol.x.copy()

    def arm_candidates(self, base, *, record=False):
        # Check three static IK poses and their approach segments on a separate
        # MjData. Neither jaw closes, no object is lifted, and no rollout is run.
        candidates=[]
        for arm in range(2):
            trials=[]
            for pitch in (20,35,45,55):
                ori=Rotation.from_euler('y',pitch,degrees=True)
                offset=.04 if self.s.target_name in ('GreenBottle','YellowBottle') else .025
                dest=self.aim+[0,0,offset]
                seed=np.array([.379,.65 if arm==0 else -.65,1.1,-1.2,.3,0.,0.])
                prev=self.read_q.copy(); first=None
                try:
                    for k,pt in enumerate((dest+[0,0,.12],dest,dest+[0,0,.10])):
                        self.forward(self.test,base,prev)
                        sol=self.ik(arm,pt,ori,seed)
                        if first is None:first=sol.copy()
                        q=prev.copy();q[self.indices[arm]]=sol
                        self.joint_grip(q,arm,.58)
                        for u in np.linspace(.05,1,20):
                            self.forward(self.test,base,prev+u*(q-prev))
                            self.safety.sample()
                            f,bad=self.test.contacts()
                            if bad or any(f):raise ValueError('obstructed approach')
                        prev=q;seed=sol
                    reach=abs(((self.aim[:2]-base[:2]) @ rot(base[2]))[1]-(.266 if arm==0 else -.266))
                    trials.append(dict(pitch=pitch,reachable=True))
                    candidates.append((reach,pitch,arm,first,ori,offset))
                    break
                except ValueError as err:
                    trials.append(dict(pitch=pitch,reachable=False,reason=str(err)))
            if record:
                self.report['arm_candidates'].append(dict(observation=self.obs_id,arm=self.s.arms[arm],tests=trials))
        return candidates

    def select(self):
        candidates=self.arm_candidates(self.base,record=True)
        if not candidates:return False
        _,pitch,self.arm,self.seed,self.orientation,self.z_offset=min(candidates,key=lambda a:a[:3])
        self.active=self.s.arms[self.arm]
        for checks in (self.safety,self.checks):checks.select(self.arm)
        self.pads=InnerPadContacts(self.s.model,self.active,self.s.target_name)
        self.report.update(active_arm=self.active,parked_arm=self.s.arms[1-self.arm],pitch_deg=pitch)
        print('SELECT',self.active,pitch,flush=True)
        return True

    def survey(self):
        # Keep the chassis parked. The horizontal camera field extends past the
        # +/-90 degree neck limits, allowing the lateral views to include the rear wall.
        for yaw in (0,-45,-90,90,45):
            self.look(yaw,35,'Look down for retreat')
            self.look(yaw,-12,'Measure walls')
        self.heading=self.base[2]
        self.chart=self.grid.planes(self.start)
        self.height=self.chart.height
        self.report['observed_room']=vars(self.chart)

    def survey_turn(self, goal):
        # The initial pose was collision-checked at reset. Limit an in-place
        # camera survey there to the interior bounded by the measured walls
        # and table. Also reject positive depth returns throughout its sweep.
        # The independent whole-body check still runs before every live step.
        if not np.allclose(self.base[:2],self.start[:2],rtol=0,atol=1e-8):
            raise Stop('No observed-clear base adjustment away from the survey pivot')
        c=self.chart
        for alpha in np.linspace(0,1,12):
            b=self.base+alpha*(goal-self.base)
            _,cells=self.grid.footprint(b)
            xy=(cells-N//2+.5)*STEP
            if (self.grid.blocked[tuple(cells.T)].any() or
                xy[:,0].min()<c.back+.04 or xy[:,1].min()<c.side+.04 or
                xy[:,0].max()>c.outer_x-.04):
                raise Stop('Measured obstacle limits the in-place camera survey')
        return goal

    def station_step(self):
        # Approach straight ahead while the observed near edge leaves room.
        # At the limit, only turn or retreat if a short, observed-clear move
        # leads to a feasible arm approach in the independent kinematic model.
        forward=rot(self.base[2])[:,0]
        clearance=self.chart.outer_x-self.grid.hull.points[:,0].max()-.045-self.base[0]
        distance=min(.06,clearance)
        if distance>.002:
            straight=self.base.copy()
            straight[2]=self.heading
            goal=straight+np.r_[distance*rot(self.heading)[:,0],0.]
            try:
                self.grid.require_path(straight,goal)
                if abs(self.base[2]-self.heading)>1e-6:
                    back=self.base.copy()
                    back[2]+=np.clip(self.heading-self.base[2],-.105,.105)
                    self.grid.require_path(self.base,back)
                    return back
                return goal
            except ValueError:
                pass
        for delta in (np.r_[0.,0.,.10],np.r_[0.,0.,-.10],
                      np.r_[0.,0.,.24],np.r_[0.,0.,-.24],np.r_[-.06*forward,0.]):
            goal=self.base+delta
            try:self.grid.require_path(self.base,goal)
            except ValueError:continue
            if self.arm_candidates(goal):
                return goal
        if np.linalg.norm(self.base[:2]-self.start[:2])<1e-8:
            if abs(self.scan_limit-self.base[2])<1e-6:
                self.scan_limit=self.heading+np.deg2rad(70)
            delta=np.clip(self.scan_limit-self.base[2],-.105,.105)
            if abs(delta)>.001:
                return self.survey_turn(self.base+np.r_[0.,0.,delta])
        raise Stop('No observed-clear grasp station within the next motion segment')

    def choose_grasp_station(self):
        self.scan_limit=self.heading-np.deg2rad(60)
        for _ in range(56):
            if np.linalg.norm(self.base[:2]-self.start[:2])<1e-8 and abs(self.base[2]-self.heading)>.01:
                self.look(0,35,'Observe near floor')
                self.look(-70,35,'Observe retreat floor')
            relative=rot(self.base[2]).T @ (self.aim[:2]-self.base[:2])
            self.target_yaw=np.rad2deg(np.arctan2(relative[1],relative[0]))
            for offset in (0,-10,10,-20,20):
                self.look(self.target_yaw+offset,14,'Observe bottle at grasp station')
                if self.locate(initial=True):break
            else:raise Stop('No fresh bottle depth at the stopped grasp station')
            chosen=self.select()
            self.report['grasp_station_checks'].append(dict(time_s=self.tick*TICK,
                    observation=self.obs_id,base=self.base.tolist(),bottle=self.aim.tolist(),
                    selected_arm=self.active if chosen else None))
            print('STATION',self.obs_id,self.base.round(4),self.active,flush=True)
            if chosen:return
            self.send('Adjust grasp station',base=self.station_step())
        raise Stop('Grasp station adjustment did not converge')

    def move_arm(self, target, ori, label, *, pre=False):
        idx=self.indices[self.arm]
        self.forward(self.test,self.base,self.read_q)
        sol=self.ik(self.arm,target,ori,self.seed if pre else self.read_q[idx])
        dq=sol-self.read_q[idx]
        scale=min(1.,.50/max(np.max(abs(dq[1:])),1e-9),.045/max(abs(dq[0]),1e-9))
        q=self.read_q.copy();q[idx]+=scale*dq
        if pre:
            # Preserve the checked interpolation to the raised pregrasp waypoint.
            current=q[self.grips[self.arm][0]]/self.s.model.jnt_range[self.s.finger_ids[self.arm][0],1]
            self.joint_grip(q,self.arm,current+scale*(.58-current))
        self.send(label,q=q)
        return scale==1.

    def fresh_aim(self):
        if self.locate():return
        for dy in (0,-12,12,-22,22):
            self.look(self.target_yaw+dy,13,'Reacquire bottle')
            if self.locate():return
        raise Stop('Bottle occluded in head RGB-D without reliable wrist confirmation')

    def grasp(self):
        self.look(self.target_yaw,14,'Observe bottle')
        for _ in range(30):
            self.fresh_aim()
            if self.move_arm(self.aim+[0,0,self.z_offset+.12],self.orientation,'Approach',pre=True):break
        else:raise Stop('Pregrasp convergence')
        for _ in range(32):
            self.fresh_aim()
            pos,R=pose(self.s.data,self.s.mounts[self.arm])
            tip=pos+R.apply(GRASP_CENTER_M)
            goal=self.aim+[0,0,self.z_offset]
            target=goal+[0,0,max(0.,tip[2]-goal[2]-.016)]
            reached=self.move_arm(target,self.orientation,'Lower to bottle')
            if reached and np.linalg.norm(target-goal)<.001:break
        else:raise Stop('Approach convergence')
        self.fresh_aim()
        self.close_observed_gripper()
        self.lift_grasped_bottle()

    def close_observed_gripper(self, label='Close gripper'):
        # With the wrist and chassis held fixed, the target's registered colour
        # silhouette should stay in place while only the two fingers close.
        reference=self.wrist_masks[self.arm].copy()
        fixed_pose=self.read_q[self.indices[self.arm]].copy()
        self.report['closure_min_wrist_iou']=1.
        for _ in range(35):
            if not np.array_equal(self.read_q[self.indices[self.arm]],fixed_pose):
                raise Stop('Wrist pose changed during closure')
            current=self.wrist_masks[self.arm]
            iou=np.count_nonzero(reference & current)/max(1,np.count_nonzero(reference | current))
            if self.wrist_pixels[self.arm]<12 or iou<.65:
                raise Stop('Target moved or disappeared in the closing wrist view')
            self.report['closure_min_wrist_iou']=min(self.report['closure_min_wrist_iou'],iou)
            self.visual_source='registered wrist silhouette / gripper encoders'
            q=self.read_q.copy();finger=self.s.finger_ids[self.arm][0]
            opening=q[self.grips[self.arm][0]]/self.s.model.jnt_range[finger,1]
            if opening<.12:raise Stop('No bilateral contact')
            self.joint_grip(q,self.arm,opening-.025)
            self.send(label,q=q,closing=True)
            if self.pads.valid(self.pads.measure(self.s.data)):break
        else:raise Stop('Gripper did not close on the target')

    def lift_grasped_bottle(self):
        if not self.pads.valid(self.pads.measure(self.s.data)):
            raise Stop('Both inner finger pads must contact the target before lift')
        pos,R=pose(self.s.data,self.s.mounts[self.arm])
        actual,ori=pose(self.s.data,self.s.target)
        # Physics attachment under the requested no-slip assumption. Controller
        # stores its own independently measured wrist-to-bottle transform.
        self.attached=(R.inv().apply(actual-pos),R.inv()*ori)
        self.bottle_in_wrist=R.inv().apply(self.aim-pos)
        self.report['grasp_time_s']=self.tick*TICK
        self.report['grasp_estimate_m']=self.aim.tolist()
        self.report['pad_contacts_at_grasp']=self.pads.measure(self.s.data)
        self.visual_source='bilateral pads / lift encoder'
        lift_goal=min(self.s.model.joint('lift_joint').range[1],self.read_q[self.s.lift_pos]+.23)
        while lift_goal-self.read_q[self.s.lift_pos]>.0001:
            if not self.pads.valid(self.pads.measure(self.s.data)):raise Stop('Grip lost during lift')
            q=self.read_q.copy();q[self.s.lift_pos]+=min(.035,lift_goal-q[self.s.lift_pos])
            self.send('Lift bottle',q=q)
        self.report['raised_estimate_m']=self.carried_center().tolist()

    def carried_center(self):
        pos,R=pose(self.s.data,self.s.mounts[self.arm])
        return pos+R.apply(self.bottle_in_wrist)

    def stow_bottle(self):
        # Shorten the radius swept by the bottle while keeping its orientation.
        start=self.carried_center()
        local=np.array([.42,.23 if self.arm==0 else -.23])
        target=np.r_[self.base[:2]+rot(self.base[2])@local,start[2]]
        _,wrist=pose(self.s.data,self.s.mounts[self.arm])
        for _ in range(48):
            center=self.carried_center()
            delta=target-center
            if np.linalg.norm(delta)<.004:return
            step=delta*min(1.,.035/np.linalg.norm(delta))
            self.move_arm(center+step+wrist.apply(GRASP_CENTER_M-self.bottle_in_wrist),
                          wrist,'Retract held bottle')
        raise Stop('Held bottle did not reach its transport posture')

    def drive(self,goal,label):
        for _ in range(120):
            delta=goal-self.base
            if np.linalg.norm(delta)<1e-5:return
            b=self.base+delta*min(1.,.10/max(np.linalg.norm(delta[:2]),1e-9),.27/max(abs(delta[2]),1e-9))
            try:
                self.grid.require_path(self.base,b)
            except ValueError:
                at_pivot=np.linalg.norm(self.base[:2]-self.start[:2])<1e-8
                if at_pivot and abs(delta[2])>1e-6 and np.linalg.norm(delta[:2])<1e-8:
                    self.send(label,base=self.survey_turn(b))
                    continue
                # Look into the upcoming footprint from the current position.
                for yaw,pitch in ((-90,35),(90,35),(-55,32),(55,32),(0,35),(0,10)):
                    self.look(yaw,pitch,'Inspect floor before moving')
                    try:self.grid.require_path(self.base,b);break
                    except ValueError:pass
                else:
                    try:self.grid.require_path(self.base,b)
                    except ValueError as err:raise Stop(str(err)) from err
                continue
            self.send(label,base=b)
        raise Stop('Base waypoint convergence')

    def carry_path_clear(self, start, end):
        try:
            self.grid.require_path(start,end)
        except ValueError:
            if np.linalg.norm(start[:2]-self.start[:2])>1e-8 or np.linalg.norm(end[:2]-start[:2])>1e-8:
                return False
            try:self.survey_turn(end)
            except Stop:return False
        # Check the held object and both arms on the independent geometry too.
        n=int(np.ceil(max(np.linalg.norm(end[:2]-start[:2])/.025,abs(end[2]-start[2])/.09)))
        for u in np.linspace(0,1,max(n,1)+1):
            self.forward(self.test,start+u*(end-start),self.read_q)
            try:self.validate(self.test,self.safety)
            except (ValueError,Stop):return False
        return True

    def enter_long_aisle(self, lane_y):
        # Prefer directions in the observed free space. A diagonal segment is
        # executed by turning first and then driving straight in body coordinates.
        dest=np.array([self.chart.outer_x-.24,lane_y])
        for _ in range(45):
            if abs(self.base[1]-lane_y)<.055:
                aligned=np.r_[self.base[:2],self.heading]
                if self.carry_path_clear(self.base,aligned):
                    self.drive(aligned,'Face long aisle')
                    return self.base[:2].copy()
            for scan in range(2):
                best=None
                for degrees in (-85,-70,-55,-40,-25,-10,0):
                    yaw=self.heading+np.deg2rad(degrees)
                    facing=np.r_[self.base[:2],yaw]
                    if not self.carry_path_clear(self.base,facing):continue
                    for distance in (.075,.04,.02,.01):
                        goal=facing+np.r_[distance*rot(yaw)[:,0],0.]
                        progress=np.linalg.norm(self.base[:2]-dest)-np.linalg.norm(goal[:2]-dest)
                        score=progress-.012*abs(yaw-self.base[2])
                        if progress<.003 or (best and score<=best[0]):continue
                        if self.carry_path_clear(facing,goal):best=(score,facing,goal)
                if best:break
                if scan==0:
                    for yaw in (-90,-45,0,45,90):
                        self.look(yaw,35,'Observe route into aisle')
            if best is None:raise Stop('No observed-clear progress into the long aisle')
            _,facing,goal=best
            self.look(0,35,'Observe route into aisle')
            self.drive(facing,'Turn into observed aisle')
            self.drive(goal,'Carry into observed aisle')
        raise Stop('Long aisle entry did not converge')

    def survey_transport_corridor(self):
        # Register the near floor from all chassis headings now that the bottle
        # is inside the measured turning bay. Each view comes from a live pose.
        if np.linalg.norm(self.base[:2]-self.start[:2])<1e-8:
            self.look(0,35,'Inspect floor with payload stowed')
            for quarter in range(1,5):
                goal=self.heading-quarter*np.pi/2
                self.drive(np.r_[self.base[:2],goal],'Survey transport corridor')
                self.look(-60,35,'Inspect transport corridor')
                self.look(60,35,'Inspect transport corridor')
                self.look(0,35,'Inspect transport corridor')
            self.heading-=2*np.pi

    def carry(self):
        self.find_rim()
        self.stow_bottle()
        c=self.chart
        self.survey_transport_corridor()
        h=self.heading; side=h+np.pi/2
        corner=self.enter_long_aisle((c.side+c.outer_y)/2)
        for yaw,pitch in ((0,-15),(-50,0),(55,0),(40,23),(26,34),(-30,25),(0,14)):
            self.look(yaw,pitch,'Map long aisle')
        cargo=self.carried_center()[:2]-self.base[:2]
        dock=self.rim[:2]-rot(np.pi/2)@cargo
        dock[1]=min(dock[1],c.outer_y-self.grid.hull.points[:,0].max()-.06)
        mid=(corner[0]+dock[0])/2
        self.drive(np.r_[mid,corner[1],h],'Carry alongside table')
        for yaw,pitch in ((35,30),(65,30),(15,24),(0,14)):
            self.look(yaw,pitch,'Observe docking floor')
        self.drive(np.r_[dock[0],corner[1],h],'Carry alongside table')
        self.drive(np.r_[dock[0],corner[1],side],'Turn toward cylinder')
        self.drive(np.r_[dock,side],'Approach cylinder')
        self.find_rim()
        initial_z=self.carried_center()[2]
        _,R=pose(self.s.data,self.s.mounts[self.arm])
        for label in ('Align above rim','Lower above rim'):
            for _ in range(45):
                if not self.measured_rim():self.find_rim()
                cur=self.carried_center()
                goal=self.rim.copy()
                goal[2]=initial_z if label=='Align above rim' else self.rim[2]+.05+self.s.model.geom(self.s.target_name).size[1]
                delta=goal-cur
                if np.linalg.norm(delta)<.0015:break
                step=delta*min(1.,.016/max(np.linalg.norm(delta),1e-8))
                tip=cur+step+R.apply(GRASP_CENTER_M-self.bottle_in_wrist)
                self.move_arm(tip,R,label)
            else:raise Stop('Rim alignment convergence')
        # Geometry truth is used here solely for terminal evaluation.
        ids=[i for i in range(self.s.model.ngeom) if 'MeasuringCylinder_Wall_' in self.s.model.geom(i).name]
        rim=self.s.data.geom_xpos[ids].mean(axis=0)
        rim[2]=max(self.s.data.geom_xpos[i,2]+self.s.model.geom_size[i,2] for i in ids)
        bottle=self.s.data.xpos[self.s.target]
        err=float(np.linalg.norm(bottle[:2]-rim[:2]))
        gap=float(bottle[2]-self.s.model.geom(self.s.target_name).size[1]-rim[2])
        self.report.update(horizontal_error_m=err,bottom_gap_m=gap)
        if err>.005 or abs(gap-.05)>.005:raise Stop('Endpoint outside 5 mm tolerance')

    def run(self):
        self.grid.mark_base(self.base)
        for yaw in (0,30,-30,55,-55):
            self.look(yaw,14,'Locate random target')
            self.height=line_mode(np.vstack(self.grid.flat)[:,2],60)
            if self.height is not None and self.locate(initial=True):break
        else:raise Stop('Insufficient initial RGB-D bottle observations')
        self.survey()
        self.choose_grasp_station()
        self.grasp()
        self.carry()

    def finish(self, error):
        self.label('Complete' if error is None else 'Stopped')
        self.report.update(success=error is None,stop_reason=error,final_time_s=self.tick*TICK,
                           observations=self.obs_id,elbow_min_m=self.checks.mins,final_base=self.base.tolist())
        self.frame()
        for _ in range(12):self.video.append_data(self.last_frame)
        self.video.close();self.log.close()
        if error:
            np.savez_compressed(self.out/'stopped-floor.npz',free=self.grid.free,blocked=self.grid.blocked,
                                swept=self.grid.swept,hull=self.grid.hull.points)
        (self.out/'report.json').write_text(json.dumps(self.report,indent=2,allow_nan=False))
        print('RESULT',self.report['success'],self.stage,error,self.report['actions'],flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    SensorNoise.add_arguments(parser)
    parser.add_argument('geometry',type=Path);parser.add_argument('output',type=Path)
    parser.add_argument('--seed',type=int,default=None)
    args=parser.parse_args()
    seed=secrets.randbits(48) if args.seed is None else args.seed
    args.output.mkdir()
    sim,b,rejected=reset(json.loads(args.geometry.read_text()),args.output,np.random.default_rng(seed),
                         sensor_noise=SensorNoise.from_args(args))
    print('DRAW',seed,sim.target_name,b,'initial collisions rejected',len(rejected),flush=True)
    try:
        loop=Loop(sim,b,args.output,seed,rejected)
        try:loop.run()
        except (Stop,ValueError) as exc:loop.finish(str(exc))
        else:loop.finish(None)
    finally:sim.renderer.close()


if __name__=='__main__':
    main()
