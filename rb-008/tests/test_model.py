import json
import unittest
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from model.src.inspection import props, valid
from rl.control import JOINTS, MODEL, STATICS, URDF
from rl.env import RobbieEnv


class ModelTests(unittest.TestCase):
    def test_inertias_axes_and_meshes(self):
        root = ET.parse(MODEL / "rb-008.urdf")
        links = root.findall("link")
        joints = root.findall("joint")
        self.assertEqual((len(links), len(joints)), (70, 69))
        self.assertEqual(len(root.findall("link/collision/geometry/box")), 112)
        virtual = {
            f"{side}_shoulder_{axis}"
            for side in ("left", "right")
            for axis in ("yaw", "roll")
        }
        mass = 0
        for link in links:
            inertial = link.find("inertial")
            if link.get("name") in virtual:
                self.assertIsNone(inertial)
                continue
            m, _, inertia = props(inertial)
            self.assertGreater(m, 0)
            self.assertTrue(valid(inertia), link.get("name"))
            mass += m
        self.assertAlmostEqual(mass, 84.89)
        for joint in joints:
            axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
            self.assertAlmostEqual(np.linalg.norm(axis), 1.0, places=6)
        meshes = {
            MODEL / mesh.get("filename")
            for mesh in root.findall("link/visual/geometry/mesh")
        }
        self.assertEqual(len(meshes), 274)
        self.assertEqual(meshes, set((MODEL / "meshes").glob("*.stl")))

    def test_fixed_upper_body(self):
        root = ET.parse(MODEL / "rb-008.urdf")
        for path in (MODEL / "rb-008_walk.urdf", URDF):
            robot = ET.parse(path)
            for j in root.findall("joint"):
                name = j.get("name")
                copy = robot.find(f"joint[@name='{name}']")
                self.assertEqual(
                    copy.get("type"), "revolute" if name in JOINTS else "fixed"
                )
                self.assertEqual(copy.find("origin").attrib, j.find("origin").attrib)
                if name in JOINTS:
                    self.assertEqual(copy.find("limit").attrib, j.find("limit").attrib)

    def test_simulator_against_statics(self):
        env = RobbieEnv()
        env.reset()
        report = json.loads(STATICS.read_text())["neutral"]
        self.assertAlmostEqual(mj.mj_getTotalmass(env.model), report["mass_kg"])
        np.testing.assert_allclose(
            env.data.body("pelvis").subtree_com, report["com_m"], atol=1e-6
        )
        for name in ("six_feet", "tripod_A", "tripod_B"):
            case = report[name]
            self.assertGreater(case["support_margin_mm"], 0)
            self.assertLess(case["max_utilization"], 1)
            np.testing.assert_allclose(case["force_residual_N_Nm"], 0, atol=1e-6)
        # Independent inverse statics via simulator Jacobians at the six soles.
        d = env.data
        tau = d.qfrc_bias.copy()
        for foot, force in report["six_feet"]["normal_forces_N"].items():
            jac = np.empty((3, env.model.nv))
            mj.mj_jac(
                env.model,
                d,
                jac,
                None,
                np.array(report["feet_m"][foot]),
                env.model.body(foot).id,
            )
            tau -= force * jac[2]
        np.testing.assert_allclose(tau[:6], 0, atol=1e-5)
        np.testing.assert_allclose(tau[env.v], env.controller.bias, atol=1e-5)
