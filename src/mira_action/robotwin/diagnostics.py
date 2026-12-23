import numpy as np


class ContactAudit:
    def __init__(self, robot, scene):
        self.scene = scene
        self.fingers = {}
        self.robotids = set()
        for side in ["left", "right"]:
            ent = getattr(robot, side + "_entity")
            self.robotids.update(l.entity.get_per_scene_id() for l in ent.get_links())
            for joint, _, _ in getattr(robot, side + "_gripper"):
                self.fingers[joint.get_child_link().entity.get_per_scene_id()] = (
                    side,
                    joint.get_name(),
                )

    def sample(self):
        out = []
        for c in self.scene.get_contacts():
            a, b = c.bodies
            impulse = float(sum(np.linalg.norm(p.impulse) for p in c.points))
            if impulse < 1e-7:
                continue
            for finger, other in [(a, b), (b, a)]:
                fid = finger.entity.get_per_scene_id()
                oid = other.entity.get_per_scene_id()
                if fid not in self.fingers or oid in self.robotids:
                    continue
                side, joint = self.fingers[fid]
                out.append(
                    dict(
                        side=side,
                        joint=joint,
                        other_id=oid,
                        other=other.entity.get_name(),
                        impulse=impulse,
                    )
                )
        return out


def success_components(task, name):
    if name == "beat_block_hammer":
        h = task.hammer.get_functional_point(0, "pose").p
        b = task.block.get_functional_point(1, "pose").p
        return dict(
            hammer_block_xy_abs_m=np.abs(h[:2] - b[:2]).tolist(),
            xy_threshold_m=0.02,
            hammer_block_contact=bool(
                task.check_actors_contact(task.hammer.get_name(), task.block.get_name())
            ),
        )
    if name == "place_burger_fries":
        a = np.linalg.norm(
            task.tray.get_functional_point(0, "pose").p[:2]
            - task.hamburg.get_functional_point(0, "pose").p[:2]
        )
        b = np.linalg.norm(
            task.tray.get_functional_point(1, "pose").p[:2]
            - task.frenchfries.get_functional_point(0, "pose").p[:2]
        )
        return dict(
            burger_to_target_m=float(a),
            fries_to_target_m=float(b),
            threshold_m=0.08,
            left_open=bool(task.is_left_gripper_open()),
            right_open=bool(task.is_right_gripper_open()),
        )
    if name == "place_can_basket":
        can = task.can.get_pose()
        basket = task.basket.get_pose()
        axis = basket.to_transformation_matrix()[:3, :3] @ np.array([0, 1, 0])
        return dict(
            can_height_gain_m=float(can.p[2] - task.object_start_height),
            basket_height_gain_m=float(basket.p[2] - task.start_height),
            height_threshold_m=0.02,
            basket_up_dot=float(axis[2]),
            up_threshold=0.5,
            can_basket_L1_m=float(np.abs(can.p - basket.p).sum()),
            distance_threshold_m=0.15,
            can_table_contact=bool(task.check_actors_contact("071_can", "table")),
            can_basket_contact=bool(task.check_actors_contact("071_can", "110_basket")),
        )
    return {}
