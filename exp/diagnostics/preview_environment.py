"""Read-only environment distance survey. Never authorizes motion."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import yaml

from grasp.x1_real_kinematics import HeadRGBDMapper, solve_arm_ik
from navigation.navigation import surface, world
from safety.wrist_geometry import wrist_model
from navigation.station_motion import Scene, Blocked
from safety.official_enclosures import enclosures
from tasks.observations import load_real


def survey(folder, site):
    pre = json.loads((folder/'preflight.json').read_text())
    pose = np.array(pre['pose'])
    context = dict(stage='grasp', target='green', scene=site)
    image = load_real(folder/'preflight', context, None, None)
    (folder/'target.jpg').write_bytes(image)
    b, bottle = context['body'], context['bottle']
    mapper = HeadRGBDMapper()
    model = wrist_model(site)
    points = surface(SimpleNamespace(mapper=mapper),
                     dict(body=b, step_dir=folder/'preflight'), pose, None, site.get('self_mask_m', .008), model)
    scene = Scene(points, site['verified_bounds_m'], model)
    target = [*bottle['center_xy_m'], bottle['top_z_m']+.08]
    rows = {}
    for side, yaws in [('left', [-45, -30, -15]), ('right', [20, 35, 50])]:
        start = np.array(b['q_'+side])
        for yaw in yaws:
            for pitch in (28, 35):
                tag = f'{side}_{yaw}_{pitch}'
                goal, _ = solve_arm_ik(side, target, pitch, yaw, b['lift_m'], start, 0)
                if goal is None:
                    rows[tag] = dict(error='IK')
                    continue
                n = max(1, int(np.ceil(np.max(abs(goal-start))/.006)))
                row = rows[tag] = dict(steps=n)
                try:
                    for i, q in enumerate(np.linspace(start, goal, n+1)):
                        shapes = enclosures(dict(b, **{'q_'+side: q}), None, scene.cables)
                        for kind, moving in [('rigid', lambda name: name.startswith(side+'_arm')),
                                             ('cable', lambda name: name == side+'_wrist_cable')]:
                            # Query nearby points up to 5 cm beyond the bounding radius.
                            # Zero here is a search parameter only, never an acceptance margin.
                            gap, link, xyz = scene.clearance(shapes, pose, 0., moving=moving)
                            if gap < row.get(kind, {}).get('gap_m', np.inf):
                                row[kind] = dict(gap_m=gap, link=link, point=xyz, step=i)
                except Blocked as exc:
                    row['error'] = str(exc)
                print(tag, row.get('error'), *(round(row[k]['gap_m'],4) for k in ('rigid','cable') if k in row))
    # Project each distinct witness back into the observation frame (not the future pose).
    overlay = cv2.imread(str(folder/'preflight/head_rgb.jpg'))
    boxes = enclosures(b)[1]
    witnesses = {}
    for row in rows.values():
        for kind in ('rigid', 'cable'):
            if kind not in row:
                continue
            item = row[kind]
            point = tuple(item['point'])
            if point not in witnesses:
                xyz = world(np.array([point]) - [*pose[:2], 0], [0, 0, -pose[2]])[0]
                gap, link = min((float(np.linalg.norm(np.maximum(abs((xyz-c) @ r)-half, 0))), name)
                                for c, half, name, r in boxes)
                uv = mapper.project_base_to_rgb(xyz, b['lift_m'], *b['head_pitch_yaw_rad'])[0]
                number = len(witnesses)+1
                witnesses[point] = dict(id=number, pixel=uv.tolist(), nearest_initial_link=link,
                                        initial_box_gap_m=gap, point_base_m=xyz.tolist())
                u, v = np.rint(uv).astype(int)
                cv2.circle(overlay, (u,v), 8, (0,0,255), 2)
                cv2.putText(overlay, str(number), (max(0,min(u+10,overlay.shape[1]-30)), max(25,v-12)),
                            cv2.FONT_HERSHEY_SIMPLEX, .7, (0,0,255), 2)
            item['witness'] = witnesses[point]['id']
    if not cv2.imwrite(str(folder/'environment-witnesses.jpg'), overlay):
        raise OSError('Could not save witness overlay')
    return dict(witnesses=list(witnesses.values()), cable_model=('routes' if 'cable_routes' in site
                else 'spheres' if 'cables' in site else 'fallback'), observation=context['observation_id'], bottle=bottle, target=target,
                scope='Observed points only, including target. Single view, provisional bounds and support. '
                      'No clearance approval. Missing distances mean no nearby returns.',
                margin_m=site.get('margin_m'), results=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('site', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    report = survey(args.folder, yaml.safe_load(args.site.read_text()))
    (args.output or args.folder/'environment-preview.json').write_text(json.dumps(report, indent=2, allow_nan=False))
