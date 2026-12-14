"""Audit saved X1 actions offline. No SDK, network, or robot writes."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


SIDES = ('left', 'right')


def array(value, shape, label):
    data = np.asarray(value, dtype=float)
    if data.shape != shape or not np.isfinite(data).all():
        raise ValueError(f'{label}: expected finite shape {shape}, got {data.shape}')
    return data


def read_snapshot(preflight, side):
    data = preflight['readbacks']
    message = data[side + '_pose']['message']
    frame = message['header']['frameId']
    if frame != side + '_arm_neutral':
        raise ValueError(f'Unexpected SDK reference frame {frame}')
    pose = message['pose']
    xyz = array([pose['position'].get(k, 0) for k in 'xyz'], (3,), side + ' SDK xyz')
    quat = array([pose['orientation'].get(k, 0) for k in 'xyzw'], (4,), side + ' SDK quaternion')
    if not np.isclose(np.linalg.norm(quat), 1, atol=0.002, rtol=0):
        raise ValueError(f'{side}: invalid recorded SDK quaternion')
    grip = float(data[side + '_grip']['message']['position'])
    if not np.isfinite(grip):
        raise ValueError(f'{side}: invalid recorded SDK gripper')
    return frame, xyz, Rotation.from_quat(quat), grip


def arm_packet(record, side, source):
    if source == 'cloud':
        key = side + '_ee'
        s, a = record['state'][key], record['actions'][key]
        start = np.r_[s['position'], s['rotation_rpy'], s['gripper']]
        targets = np.c_[a['position'], a['rotation_rpy'], a['gripper']]
    else:
        key = 'follow1_pos' if side == 'left' else 'follow2_pos'
        start, targets = record['state'][key], record['actions'][key]
    return array(start, (7,), key + ' initial'), array(targets, (32, 7), key + ' targets')


def replay_arm(snapshot, model_start, targets):
    """Diagnostic single-pose anchor only; assuming aligned axes is NOT calibration."""
    frame, sdk_xyz, sdk_rot, sdk_grip = snapshot
    source_rot = Rotation.from_euler('xyz', model_start[3:6])
    target_rot = Rotation.from_euler('xyz', targets[:, 3:6])
    model_delta = targets[:, :3] - model_start[:3]
    provisional_xyz = sdk_xyz + model_delta
    provisional_rot = target_rot * source_rot.inv() * sdk_rot
    comparison = []
    for i, (raw, xyz, rot, delta) in enumerate(zip(targets, provisional_xyz, provisional_rot, model_delta)):
        comparison.append({
            'row': i, 'raw_model_xyz_m': raw[:3].tolist(), 'raw_model_rpy_rad': raw[3:6].tolist(),
            'raw_model_gripper': float(raw[6]), 'signed_delta_xyz_mm_assuming_aligned_axes': (delta * 1000).tolist(),
            'provisional_sdk_xyz_m': xyz.tolist(), 'provisional_sdk_quat_xyzw': rot.as_quat().tolist(),
            'orientation_change_deg': float(np.degrees((rot * sdk_rot.inv()).magnitude())),
            'gripper_sdk_target': None,
        })
    first = comparison[0]
    norms = np.linalg.norm(model_delta, axis=1)
    increments = np.linalg.norm(np.diff(np.vstack((model_start[:3], targets[:, :3])), axis=0), axis=1)
    return {
        'sdk_frame': frame, 'sdk_start_xyz_m': sdk_xyz.tolist(), 'sdk_start_gripper_raw': sdk_grip,
        'model_start': model_start.tolist(), 'single_pose_origin_offset_m': (model_start[:3] - sdk_xyz).tolist(),
        'raw_first_as_sdk_xyz_error_mm': float(np.linalg.norm(targets[0, :3] - sdk_xyz) * 1000),
        'first_position_change_mm': float(norms[0] * 1000), 'first_orientation_change_deg': first['orientation_change_deg'],
        'max_position_change_from_start_mm': float(norms.max() * 1000),
        'max_adjacent_position_step_mm': float(increments[1:].max() * 1000) if len(increments) > 1 else None,
        'gripper_raw_range': [float(targets[:, 6].min()), float(targets[:, 6].max())], 'rows': comparison,
    }


def standard_checks(snapshots, starts):
    results = []
    for label, side, index, increment in [('hold', 'left', None, 0), ('hold', 'right', None, 0),
                                          ('left_x_plus_2mm', 'left', 0, .002),
                                          ('right_y_minus_2mm', 'right', 1, -.002),
                                          ('left_gripper_only', 'left', 6, .02)]:
        for arm in SIDES:
            goal = starts[arm].copy()
            expected = np.zeros(3)
            if arm == side and index is not None:
                goal[index] += increment
                if index < 3:
                    expected[index] = increment * 1000
            replay = replay_arm(snapshots[arm], starts[arm], goal[None, :])
            row = replay['rows'][0]
            assert np.allclose(row['signed_delta_xyz_mm_assuming_aligned_axes'], expected, atol=1e-8)
            assert np.allclose(row['provisional_sdk_xyz_m'], snapshots[arm][1] + expected / 1000)
            assert row['orientation_change_deg'] < 1e-8 and row['gripper_sdk_target'] is None
            assert np.isclose(row['raw_model_gripper'] - starts[arm][6], increment if arm == side and index == 6 else 0)
            results.append({'case': label, 'arm': arm, 'signed_expected_xyz_mm': expected.tolist(), 'row': row})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recordings', type=Path, help='Directory containing the three saved JSON files')
    parser.add_argument('--output', type=Path, help='Write a new JSON report instead of printing it')
    args = parser.parse_args()
    read = lambda name: json.loads((args.recordings / name).read_text())
    preflight = read('preflight.json')
    inputs = {'cloud': read('predicted_actions.json'), 'checkpoint': read('checkpoint_prediction.json')}
    snapshots = {side: read_snapshot(preflight, side) for side in SIDES}
    sources = {}
    for source, record in inputs.items():
        packets = {side: arm_packet(record, side, source) for side in SIDES}
        sources[source] = {
            'instruction': record['instruction'],
            'arms': {side: replay_arm(snapshots[side], *packets[side]) for side in SIDES},
            'standard_checks': standard_checks(snapshots, {side: packets[side][0] for side in SIDES}),
        }
    native = inputs['checkpoint']['actions']
    lift = array(native['velocity_decomposed_odom'], (32, 3), 'checkpoint packed lift/head')[:, 0]
    lift_now = preflight['readbacks']['lift']['message']['position']
    sources['checkpoint']['body_diagnostic_local_sim_mapping_only'] = {
        'sdk_lift_m': lift_now, 'lift_first_m': float(lift[0]), 'lift_first_delta_m': float(lift[0] - lift_now),
        'base_xy_first_if_local_sim_mapping': array(native['head_pos'], (32, 2), 'checkpoint packed base xy')[0].tolist(),
        'base_yaw_first_if_local_sim_mapping': float(array(native['lift'], (32, 1), 'checkpoint packed base yaw')[0, 0]),
    }
    report = json.dumps({'mode': 'offline_diagnostic_only', 'ready_for_real_execution': False,
                         'unresolved': ['arm reference transforms need verification beyond one pose',
                                        'physical motion and speed not verified', 'gripper direction and range not verified',
                                        'checkpoint body fields interpreted only by sim mapping'],
                         'historical_preflight_sent_actions': len(preflight['sent_actions']),
                         'sources': sources}, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output:
        with args.output.open('x', encoding='utf-8') as stream:
            stream.write(report + '\n')
    else:
        print(report)


if __name__ == '__main__':
    main()
