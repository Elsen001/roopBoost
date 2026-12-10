'''
Author: SpenserCai
Date: 2023-08-20 17:28:26
version: 
LastEditors: SpenserCai
LastEditTime: 2023-08-21 17:05:30
Description: file content
'''
import os

from fastapi import FastAPI, Body

from modules.api.models import *
from modules import scripts, shared
from modules.api import api
from modules import paths_internal
import gradio as gr
from PIL import Image
from scripts.faceswap import get_models
from scripts.swapper import UpscaleOptions, swap_face, ImageResult

def get_face_restorer(str):
    for restorer in shared.face_restorers:
        if restorer.name() == str:
            return restorer
    return None

def get_full_model(model_name):
    models = get_models()
    for model in models:
        if model.split("/")[-1] == model_name:
            return model
    return None

def roop_api(_: gr.Blocks, app: FastAPI):
    @app.post("/roop/image")
    async def roop_image(
        source_image: str = Body("",title="source face image"),
        target_image: str = Body("",title="target image"),
        face_index: list[int] = Body([0],title="face index"),
        scale: int = Body(1,title="scale"),
        upscale_visibility: float = Body(1,title="upscale visibility"),
        face_restorer: str = Body("None",title="face restorer"),
        restorer_visibility: float = Body(1,title="face restorer"),
        model: str = Body("inswapper_128.onnx",title="model"),
        source_images: list[str] = Body([],title="additional source views (2-4)"),
        face_parser_model: str = Body("",title="face_parser.onnx path"),
        landmark_model: str = Body("",title="HRFFA ONNX path (high-angle 68-point landmarks)"),
        include_lips: bool = Body(True,title="swap lips"),
        include_neck: bool = Body(False,title="swap neck"),
        camera_match: bool = Body(False,title="clone target camera blur/grain"),
        relight: bool = Body(False,title="match scene light (spherical harmonics)"),
        gaze_lock: bool = Body(False,title="protect blinking / drifting eyes"),
        blend_seams: bool = Body(False,title="Laplacian pyramid seam blending"),
    ):
        s_image = api.decode_base64_to_image(source_image)
        t_image = api.decode_base64_to_image(target_image)
        extra_sources = [api.decode_base64_to_image(item) for item in source_images]
        f_index = set(face_index)
        up_options = UpscaleOptions(scale=scale, upscale_visibility=upscale_visibility,face_restorer=get_face_restorer(face_restorer),restorer_visibility=restorer_visibility)
        use_model = get_full_model(model)
        if use_model is None:
            raise Exception("Model not found")

        parser = None
        if face_parser_model:
            from scripts.flame_identity.parsing import OnnxFaceParser

            parser_path = face_parser_model
            if not os.path.isabs(parser_path):
                parser_path = os.path.join(
                    os.path.abspath(os.path.dirname(__file__)),
                    "..",
                    "models",
                    "roop",
                    parser_path,
                )
            parser = OnnxFaceParser(parser_path)

        landmark_provider = None
        if landmark_model:
            from scripts.flame_identity.extractors import (
                HRFFA68LandmarkProvider,
            )

            landmark_path = landmark_model
            if not os.path.isabs(landmark_path):
                landmark_path = os.path.join(
                    os.path.abspath(os.path.dirname(__file__)),
                    "..",
                    "models",
                    "roop",
                    landmark_path,
                )
            landmark_provider = HRFFA68LandmarkProvider(landmark_path)

        refiners = []
        if camera_match:
            from scripts.flame_identity.camera import CameraMatcher

            refiners.append(CameraMatcher())
        if relight:
            from scripts.flame_identity.relight import SphericalHarmonicsRelighter

            refiners.append(SphericalHarmonicsRelighter())
        if gaze_lock:
            from scripts.flame_identity.gaze import GazeLock

            refiners.append(GazeLock())

        seam_blender = None
        if blend_seams:
            from scripts.flame_identity.blending import PyramidBlender

            seam_blender = PyramidBlender()

        result = swap_face(
            s_image,
            t_image,
            use_model,
            f_index,
            up_options,
            source_images=extra_sources,
            face_parser=parser,
            landmark_provider=landmark_provider,
            refiner=refiners or None,
            seam_blender=seam_blender,
            include_lips=include_lips,
            include_neck=include_neck,
        )
        return {"image": api.encode_pil_to_base64(result.image())}
    
    @app.get("/roop/models")
    async def roop_models():
        models = []
        for model in get_models():
            models.append(model.split("/")[-1])
        return {"models": models}
    
try:
    import modules.script_callbacks as script_callbacks

    script_callbacks.on_app_started(roop_api)
except:
    pass

