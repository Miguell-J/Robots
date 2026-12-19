"""Lock the new upper body at zero angles for locomotion imports."""

import xml.etree.ElementTree as ET
from copy import deepcopy

revision = "rb-008"
src = ET.parse(f"{revision}.urdf").getroot()
robot = deepcopy(src)
for j in robot.findall("joint"):
    if j.get("name").startswith("leg_"):
        continue
    j.set("type", "fixed")
    for key in ("axis", "limit", "dynamics"):
        if j.find(key) is not None:
            j.remove(j.find(key))
robot.set("name", revision + "_walk")


def write(suffix):
    ET.indent(robot)
    ET.ElementTree(robot).write(
        f"{revision}_{suffix}.urdf",
        encoding="utf-8",
        xml_declaration=True,
    )


write("walk")
robot.insert(0, ET.Element("link", name="world"))
j = ET.Element("joint", name="root_joint", type="floating")
ET.SubElement(j, "parent", link="world")
ET.SubElement(j, "child", link="pelvis")
ET.SubElement(j, "origin", xyz="0 0 0.73", rpy="0 0 0")
robot.insert(1, j)
robot.set("name", "rb-008_mujoco")
write("mujoco")
