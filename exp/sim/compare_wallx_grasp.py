"""Paired WALL-X grasp trial inside the live RGB-D carry controller."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import time

import mujoco
import numpy as np
from PIL import Image
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from sim_camera import SensorNoise, image_from
from check_ex001_grasp import GRASP_CENTER_M
from closed_loop_carry import Loop, Stop, TICK, reset
from run_wallx_api_grasp import EMBODIMENT, GRIP_OPEN, PolicySession, key_from, neutral_flanges
from run_wallx_ex001 import CAMERAS, local_pose, pose


class MatchedLoop(Loop):
    rows_per_query = 12
    row_dt = .0337

    def opening(self, arm):
        joint = self.s.finger_ids[arm][0]
        return float(self.read_q[self.grips[arm][0]] / self.s.model.jnt_range[joint, 1])

    def request(self, neutral):
        sim = self.s
        color = sim.target_name.removesuffix('Bottle').lower()
        other = sim.arms[1-self.arm]
        pos, rotation = pose(sim.data, sim.lift)
        target = rotation.inv().apply(self.aim-pos)
        prompt = (f'Use only the {self.active} gripper to grasp the upright bottle containing {color} liquid '
                  f'in the tray. Keep the {other} arm still. Approach its sides with the open gripper, '
                  'place the middle inner pads around the body, and close both fingers for lifting. '
                  'The last RGB-D estimate of the bottle center in the lift frame '
                  f'(x forward, y left, z up; meters) is {target.round(3).tolist()}.')
        state = dict(head_pose=self.read_q[sim.head].tolist(), lift=[float(self.read_q[sim.lift_pos])],
                     car_pose=[0., 0., 0.])
        for i, name in enumerate(sim.arms):
            pos, rot = local_pose(sim.data, sim.mounts[i], sim.lift)
            origin, ori = neutral[i]
            state[name+'_ee'] = dict(position=(pos-origin).tolist(),
                                     rotation_rpy=(rot*ori.inv()).as_euler('xyz').tolist(),
                                     gripper=self.opening(i)*GRIP_OPEN)
        images = {}
        for name, camera in zip(('front','left_wrist','right_wrist'), CAMERAS):
            buf = io.BytesIO()
            Image.fromarray(image_from(sim, camera, frame=self.observed_tick)).save(buf, format='JPEG', quality=95)
            images[name] = buf.getvalue()
        return dict(embodiment=EMBODIMENT, normalization='provided', use_agent=True, instruction=prompt,
                    observation=dict(images=images,state=state),
                    return_body=dict(car_pose=False,head_pose=False,lift=False))

    def joints_for_row(self, row, neutral):
        sim = self.test
        self.forward(sim, self.base, self.read_q)
        mount = sim.mounts[self.arm]
        indices = self.indices[self.arm][1:]
        lower, upper = sim.model.jnt_range[sim.arm_ids[self.arm]].T
        origin, ori = neutral[self.arm]
        target = origin+row[:3]
        orientation = Rotation.from_euler('xyz',row[3:6])*ori

        def residual(q):
            sim.data.qpos[indices] = q
            mujoco.mj_forward(sim.model,sim.data)
            pos,rot = local_pose(sim.data,mount,sim.lift)
            return np.r_[pos-target,.13*(orientation.inv()*rot).as_rotvec()]

        solution = least_squares(residual,np.clip(self.read_q[indices],lower,upper),
                                 bounds=(lower,upper),max_nfev=110)
        error = residual(solution.x)
        if np.linalg.norm(error[:3])>.002 or np.linalg.norm(error[3:])>.005:
            raise Stop(f'WALL-X flange target outside fixed-lift IK tolerance '
                       f'({1000*np.linalg.norm(error[:3]):.1f} mm, '
                       f'{np.rad2deg(np.linalg.norm(error[3:])/.13):.1f} deg)')
        q = self.read_q.copy()
        q[indices] = solution.x
        opening = float(np.clip(row[6]/GRIP_OPEN,0,1))
        self.joint_grip(q,self.arm,opening)
        closing = opening <= self.opening(self.arm)+1e-6
        # Check the swept arm even when a vendor row spans only one simulator tick.
        samples = max(2,int(np.ceil(np.max(np.abs(q-self.read_q))/.035)))
        for u in np.linspace(0,1,samples+1)[1:]:
            intermediate = self.read_q+u*(q-self.read_q)
            self.forward(sim,self.base,intermediate)
            if self.validate(sim,self.safety,closing):
                return intermediate,closing
        return q,closing

    def grasp(self):
        self.look(self.target_yaw,14,'Observe bottle')
        self.fresh_aim()
        neutral = neutral_flanges(self.s)
        policy = self.policy
        stats = self.report['api']
        start = self.tick
        with (self.out/'api.jsonl').open('x',buffering=1) as log:
            for cycle in range(self.query_limit):
                self.locate()
                payload = self.request(neutral)
                obs = payload['observation']
                record = dict(query=cycle+1,sim_time_s=self.tick*TICK,observation=self.obs_id,
                              jpeg_sha256={k:hashlib.sha256(v).hexdigest() for k,v in obs['images'].items()},
                              state=obs['state'],instruction=payload['instruction'])
                began = time.monotonic()
                try:
                    arms,count = policy.predict(payload)
                except Exception as exc:
                    status = getattr(getattr(exc,'response',None),'status_code',None)
                    msg = str(exc) if type(exc) is RuntimeError and str(exc).startswith('Official WALL-X API error (') else type(exc).__name__
                    stats['service_error'] = f'{msg}' + (f' (HTTP {status})' if status else '')
                    record['service_error'] = stats['service_error']
                    log.write(json.dumps(record)+'\n')
                    raise Stop('WALL-X service: '+stats['service_error']) from exc
                record.update(latency_s=time.monotonic()-began,valid_rows=count)
                stats['queries'] += 1
                rows = arms[self.active+'_ee'][:min(count,self.rows_per_query)]
                np.savez_compressed(self.out/f'prediction-{cycle+1:03d}.npz',**arms,valid_rows=count)
                record['used'] = 0
                try:
                    for row in rows:
                        q,closing = self.joints_for_row(row,neutral)
                        target_tick = start + round((stats['executed_rows']+1)*self.row_dt/TICK)
                        self.visual_source = 'WALL-X API: three RGB views / state / last RGB-D target'
                        self.send('Approach',q=q,closing=closing,ticks=max(1,target_tick-self.tick))
                        stats['executed_rows'] += 1
                        record['used'] += 1
                        pos,rot = pose(self.s.data,self.s.mounts[self.arm])
                        # Scoring only. Ground truth never enters the API payload.
                        err = np.linalg.norm(pos+rot.apply(GRASP_CENTER_M)-self.s.data.xpos[self.s.target])
                        stats['min_pad_to_center_m'] = min(stats.get('min_pad_to_center_m',float(err)),float(err))
                        if self.pads.valid(self.pads.measure(self.s.data)):
                            stats['contact_time_s'] = self.tick*TICK
                            self.lift_grasped_bottle()
                            return
                finally:
                    record['end_time_s'] = self.tick*TICK
                    log.write(json.dumps(record)+'\n')
                    print('API',cycle+1,'valid',count,'accepted',record['used'],'rows',stats['executed_rows'],flush=True)
        raise Stop('WALL-X query budget reached before bilateral inner-pad grasp')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    SensorNoise.add_arguments(parser)
    parser.add_argument('geometry',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--key-file',required=True,type=Path)
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--queries',type=int,default=60)
    args = parser.parse_args()
    if args.queries<1:parser.error('--queries must be positive')
    policy = PolicySession(key_from(args.key_file))
    args.output.mkdir()
    sim,base,rejected = reset(json.loads(args.geometry.read_text()),args.output,np.random.default_rng(args.seed),
                              sensor_noise=SensorNoise.from_args(args))
    try:
        loop = MatchedLoop(sim,base,args.output,args.seed,rejected)
        loop.policy,loop.query_limit = policy,args.queries
        loop.report['api'] = dict(embodiment=EMBODIMENT,use_agent=True,queries=0,executed_rows=0,
                                  row_dt_s=loop.row_dt,rows_per_query=loop.rows_per_query,query_limit=args.queries)
        error = None
        try:loop.run()
        except (Stop,ValueError) as exc:error=str(exc)
        loop.report['api'].update(reconnects=policy.reconnects,model_version=policy.version)
        loop.finish(error)
    finally:
        policy.close()
        sim.renderer.close()


if __name__=='__main__':
    main()
