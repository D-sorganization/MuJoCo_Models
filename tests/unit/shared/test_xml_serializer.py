# SPDX-License-Identifier: MIT
"""Round-trip tests for the MJCF serializer."""

import xml.etree.ElementTree as ET

import mujoco
import pytest

from mujoco_models.shared.utils.xml_serializer import indent_xml, serialize_model


def test_indent_subtree_preserves_parent_tail() -> None:
    world = ET.Element("worldbody")
    ET.SubElement(world, "geom")
    world.tail = "parent content"
    indent_xml(world, level=1)
    assert world.text == "\n    "
    assert world.tail == "parent content"


def test_processing_instruction_preserves_its_tail_once() -> None:
    root = ET.Element("mujoco")
    instruction = ET.ProcessingInstruction("model", "draft")
    instruction.tail = "a & b"
    root.append(instruction)
    parser = ET.XMLParser(target=ET.TreeBuilder(insert_pis=True))
    parsed = ET.fromstring(serialize_model(root), parser=parser)
    assert parsed[0].tag is ET.ProcessingInstruction
    assert parsed[0].text == "model draft"
    assert parsed[0].tail is not None
    assert parsed[0].tail.strip() == "a & b"


@pytest.mark.integration
@pytest.mark.requires_mujoco
def test_annotated_model_compiles_without_mutating_the_tree() -> None:
    root = ET.Element("mujoco")
    world = ET.SubElement(root, "worldbody")
    world.append(ET.Comment("radius < 1 & mass > 0"))
    ET.SubElement(world, "geom", name="ball", type="sphere", size="0.1")
    before = ET.tostring(root)

    xml = serialize_model(root)

    assert ET.tostring(root) == before
    model = mujoco.MjModel.from_xml_string(xml)
    assert model.geom("ball").size[0] == pytest.approx(0.1)
    parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
    parsed = ET.fromstring(xml, parser=parser)
    assert parsed[0][0].tag is ET.Comment
    assert parsed[0][0].text == "radius < 1 & mass > 0"


@pytest.mark.parametrize("field", ["text", "tail"])
def test_character_data_round_trips(field: str) -> None:
    root = ET.Element("mujoco")
    node = ET.SubElement(root, "custom")
    value = "a & b < c ]]> d &amp;"
    setattr(node, field, value)
    result = ET.fromstring(serialize_model(root))
    assert getattr(result[0], field).strip() == value


def test_attribute_whitespace_and_special_characters_round_trip() -> None:
    value = 'bar & "weights" < >\n\r\t'
    root = ET.Element("mujoco", model=value)
    assert ET.fromstring(serialize_model(root)).get("model") == value
