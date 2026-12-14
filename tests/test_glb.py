"""Unit tests verifying glTF 2.0 binary (.glb) export, skeleton FK, and LBS equivalence."""
import json
import struct

import numpy as np
import torch
import trimesh

from animrig.body.model import ToyBody
from animrig.body.rotations import quaternion_to_matrix
from animrig.utils.glb import export_rigged_glb


def _read_glb(path: str):
    data = open(path, "rb").read()
    magic, version, length = struct.unpack("<3I", data[:12])
    assert magic == 0x46546C67 and version == 2 and length == len(data)
    j_len, j_type = struct.unpack("<2I", data[12:20])
    assert j_type == 0x4E4F534A
    gltf = json.loads(data[20 : 20 + j_len].decode("utf-8"))
    b_off = 20 + j_len
    b_len, b_type = struct.unpack("<2I", data[b_off : b_off + 8])
    assert b_type == 0x004E4942
    blob = data[b_off + 8 : b_off + 8 + b_len]
    return gltf, blob


def _read_accessor(gltf, blob, acc_idx: int):
    acc = gltf["accessors"][acc_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    dt = {5123: np.uint16, 5125: np.uint32, 5126: np.float32}[acc["componentType"]]
    dims = {"SCALAR": 1, "VEC3": 3, "VEC4": 4, "MAT4": 16}[acc["type"]]
    start = bv["byteOffset"]
    arr = np.frombuffer(blob[start : start + acc["count"] * dims * np.dtype(dt).itemsize], dtype=dt)
    if acc["type"] == "MAT4":
        return arr.reshape(acc["count"], 4, 4).transpose(0, 2, 1)  # column-major -> row-major
    return arr.reshape(acc["count"], dims) if dims > 1 else arr


def test_glb_roundtrip_and_lbs_equivalence(tmp_path):
    body = ToyBody()
    p0 = {"global_orient": np.zeros(3), "body_pose": np.zeros(3), "transl": np.zeros(3)}
    p1 = {"global_orient": np.array([0.2, -0.3, 0.1]), "body_pose": np.array([0.1, 0.2, 0.9]), "transl": np.zeros(3)}

    with torch.no_grad():
        b0 = body(p0)
        b1 = body(p1)

    glb_path = str(tmp_path / "toy_rigged.glb")
    stats = export_rigged_glb(
        out_path=glb_path,
        cloth_V_native=b0.vertices[0].numpy(),
        faces=body.faces,
        weights=body.lbs_weights,
        body_model=body,
        src_params=p0,
        A_src=b0.A[0],
        transl_src=b0.transl[0],
        scale_src=b0.scale[0],
        pose_frames=[p0, p1],
        fps=10.0,
    )
    assert stats["top4_weight_retention"] > 0.9999
    assert stats["n_anim_frames"] == 2

    # Validate trimesh loads the GLB cleanly
    scene = trimesh.load(glb_path, force="scene")
    assert len(scene.geometry) == 1

    # Reconstruct glTF skinning directly from raw GLB buffers and verify exact match with ToyBody
    gltf, blob = _read_glb(glb_path)
    prim = gltf["meshes"][0]["primitives"][0]
    V_rest = _read_accessor(gltf, blob, prim["attributes"]["POSITION"])
    J0 = _read_accessor(gltf, blob, prim["attributes"]["JOINTS_0"])
    W0 = _read_accessor(gltf, blob, prim["attributes"]["WEIGHTS_0"])
    IBMs = _read_accessor(gltf, blob, gltf["skins"][0]["inverseBindMatrices"])

    # Read animation pose frame 1 rotations (stored as [x, y, z, w])
    anim = gltf["animations"][0]
    q_by_node = {}
    t_by_node = {}
    for ch in anim["channels"]:
        data = _read_accessor(gltf, blob, anim["samplers"][ch["sampler"]]["output"])
        if ch["target"]["path"] == "rotation":
            q_xyzw = data[1]
            q_by_node[ch["target"]["node"]] = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float32)
        elif ch["target"]["path"] == "translation":
            t_by_node[ch["target"]["node"]] = data[1]

    # Forward kinematics over glTF skin joints
    skin_nodes = gltf["skins"][0]["joints"]
    node_to_joint = {n_idx: j for j, n_idx in enumerate(skin_nodes)}
    G_world = {}
    for n_idx in skin_nodes:
        nd = gltf["nodes"][n_idx]
        t_loc = t_by_node.get(n_idx, np.asarray(nd["translation"], dtype=np.float32))
        q_wxyz = q_by_node.get(n_idx, np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
        R_loc = quaternion_to_matrix(torch.from_numpy(q_wxyz)).numpy()
        M_loc = np.eye(4, dtype=np.float32)
        M_loc[:3, :3] = R_loc
        M_loc[:3, 3] = t_loc
        j = node_to_joint[n_idx]
        pj = int(body.parents[j])
        G_world[j] = M_loc if pj < 0 else (G_world[pj] @ M_loc)

    skin_mats = np.stack([G_world[j] @ IBMs[j] for j in range(len(skin_nodes))], axis=0)
    V_h = np.concatenate([V_rest, np.ones((len(V_rest), 1), dtype=np.float32)], axis=1)
    T_vert = np.einsum("vk,vkij->vij", W0, skin_mats[J0].reshape(-1, 4, 4, 4))
    V_gltf = np.einsum("vij,vj->vi", T_vert, V_h)[:, :3]

    err = np.abs(V_gltf - b1.vertices[0].numpy()).max()
    assert err < 1e-4, f"glTF LBS mismatch vs ToyBody: max_err={err}"
