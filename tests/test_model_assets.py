"""Tests for the model-asset converters and label remapping."""

from types import SimpleNamespace

import numpy as np
import pickle

from scripts.flame_identity import (
    FACEFUSION_BISENET_LABEL_MAP,
    FlameModel,
    OnnxFaceParser,
    convert_flame_pickle,
)
from scripts.flame_identity.flame import _StoredState
from scripts.flame_identity.parsing import NOSE


def test_convert_flame_pickle_handles_stored_state_and_barycentric(tmp_path):
    n_vertices = 6
    directions = np.zeros((n_vertices, 3, 400), dtype=np.float64)
    directions[..., 0] = 1.0
    directions[..., 300] = 2.0
    payload = {
        "v_template": np.arange(n_vertices * 3, dtype=np.float64).reshape(
            n_vertices, 3
        ),
        "shapedirs": _StoredState({"x": directions}),
        "f": np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64),
    }
    model_path = tmp_path / "flame.pkl"
    with open(model_path, "wb") as handle:
        pickle.dump(payload, handle)

    landmarks_path = tmp_path / "landmarks.npz"
    np.savez(
        landmarks_path,
        lmk_face_idx=np.array([0, 1] + [0] * 66, dtype=np.uint32),
        lmk_b_coords=np.tile(np.array([0.2, 0.3, 0.5]), (68, 1)),
    )

    output_path = convert_flame_pickle(
        model_path,
        tmp_path / "flame.npz",
        landmark_embedding_path=landmarks_path,
    )

    with np.load(output_path) as data:
        assert data["v_template"].shape == (n_vertices, 3)
        assert data["shapedirs"].shape == (n_vertices, 3, 300)
        assert data["expressiondirs"].shape == (n_vertices, 3, 100)
        assert data["f"].shape == (2, 3)
        assert data["landmark_faces"].shape == (68,)
        assert data["landmark_barycentric"].shape == (68, 3)


def test_flame_model_evaluates_barycentric_landmarks(tmp_path):
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
            [1.0, 0.0, 1.0],
        ]
    )
    faces = np.array([[0, 1, 2], [0, 3, 4]])
    landmark_faces = np.arange(68) % 2
    barycentric = np.tile(np.array([0.2, 0.3, 0.5]), (68, 1))
    path = tmp_path / "flame.npz"
    np.savez(
        path,
        v_template=vertices,
        shapedirs=np.zeros((vertices.shape[0], 3, 1)),
        f=faces,
        landmark_faces=landmark_faces,
        landmark_barycentric=barycentric,
    )

    model = FlameModel(path)
    points = model.landmark_points()
    expected = np.einsum(
        "lj,ljc->lc", barycentric, vertices[faces[landmark_faces]]
    )
    np.testing.assert_allclose(points, expected)


def test_bisenet_label_map_remaps_yakhyo_order_to_canonical():
    class FakeSession:
        def get_inputs(self):
            return [SimpleNamespace(name="input")]

        def run(self, _outputs, _inputs):
            logits = np.zeros((1, 19, 2, 2), dtype=np.float32)
            logits[0, 10] = 10.0  # yakhyo nose -> canonical NOSE (2)
            return [logits]

    parser = OnnxFaceParser(
        session=FakeSession(),
        input_size=(2, 2),
        label_map=FACEFUSION_BISENET_LABEL_MAP,
    )
    labels = parser.parse(np.zeros((2, 2, 3), dtype=np.uint8))
    assert labels.shape == (2, 2)
    assert np.all(labels == NOSE)
