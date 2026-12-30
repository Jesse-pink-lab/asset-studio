"""Fits one GNM Head to the three panels of each portrait sheet (shared identity, one pose per panel).

usage: python art/fit_heads.py NAME [NAME ...]     NAME:9 = the pictures were taken with a long lens (focal length nine times the picture's height, about 2.5 m away).
Without that number the fitter takes the camera to stand a hand's length from the face, and the eyes come out too close together and too low.
Writes art/fit/NAME.npz: panels, neutral vertices, posed vertices and their pixel positions in every panel.
The detectors are large, so only one is in memory at a time and every head passes through it before it closes.
"""
import gc, sys, time
try: import ctypes; ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)      # somebody may be using this computer: wait our turn
except Exception: pass
from pathlib import Path
import numpy as np
import jax
from PIL import Image
from gnm.prediction import gnm_loader
from gnm.prediction.fitter import collection as C, first_order_fitter, forward, parameters as P
from gnm.prediction.fitter.losses import face_losses
from gnm.prediction.fitter.processors import box, gmr as gmr_p, image_io, intrinsics, landmark_weights, landmarks as lm_p, pipeline, pnp_initializer
from gnm.prediction.fitter.scenarios import collection_builder, presets, scenario
from gnm.prediction.models import catalog
from gnm.prediction.predictors import gmr, landmarks
from gnm.prediction.predictors.backends import tflite
from gnm.prediction.predictors.detectors import iterative_detector
from gnm.shape import gnm_jax, gnm_numpy

root = Path(__file__).resolve().parent
(root / "fit").mkdir(exist_ok=True)
# Every head compiles the same solver, so keep the compiled steps on disk between runs.
jax.config.update("jax_compilation_cache_dir", str(root.parent / "third_party" / "jaxcache"))
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.5)
V4, HEAD = gnm_numpy.GNMMajorVersion.V4, gnm_numpy.GNMVariant.HEAD
LENS = {a.split(":")[0]: float(a.split(":")[1]) if ":" in a else 1.0 for a in sys.argv[1:]}; names, t0 = list(LENS), time.time()
cpu = tflite.TFLiteOptions(num_threads=6)
g_np = gnm_loader.load_gnm_from_remote(gnm_numpy.GNM, version=V4, variant=HEAD)
g_jx = gnm_jax.GNM.from_gnm(g_np)
say = lambda *a: print(f"[{time.time() - t0:4.0f}s]", *a, flush=True)
run = lambda steps, state: pipeline.ProcessorPipeline(processors=tuple(steps)).process(*state)

def panels(name):
    im = Image.open(root / "refs" / f"head_{name}.png").convert("RGB")
    w, h = im.size
    # The sheet's thirds, each padded to a common width.
    return [np.asarray(im.crop((round(w * i / 3), 0, round(w * i / 3) + w // 3, h))) for i in range(3)]

views = {n: panels(n) for n in names}
build = {n: collection_builder.CollectionBuilder.from_scenario(scenario.Scenario.SINGLE_PERSON_IMAGES, gnm_np=g_np, image_processor=image_io.ImageProcessor.from_images(views[n])) for n in names}
state = {n: (C.Collection(), P.FittingParameters()) for n in names}

lm = landmarks.LandmarkModel.from_remote(version=V4, variant=HEAD, preset=catalog.LandmarkModelPreset.VIT_LARGE, backend_options=cpu); say("landmark model loaded")
for n in names:
    state[n] = run([build[n].processors[0], box.IndependentImageBoxProcessor(detector=iterative_detector.IterativeDetector(model=lm)),
                    lm_p.DenseLandmarksProcessor(model=lm, refinement_steps=1), *build[n].processors[1:], landmark_weights.OutOfFrameWeightsProcessor(),
                    intrinsics.IntrinsicsFromImageSizeProcessor(focal_scale=LENS[n])], state[n]); say(n, "landmarks")
lm.close() if hasattr(lm, "close") else None; del lm; gc.collect()

gm = gmr.GMRModel.from_remote(version=V4, variant=HEAD, preset=catalog.GMRModelPreset.VIT_LARGE, signature="inference_with_camera_to_image", backend_options=cpu); say("mesh model loaded")
for n in names: state[n] = run([gmr_p.GMRProcessor(model=gm, gnm_np=g_np)], state[n]); say(n, "first mesh")
gm.close() if hasattr(gm, "close") else None; del gm; gc.collect()

for n in names:
    fit = first_order_fitter.FirstOrderFitter(
        stages=presets.same_person_preset(),
        forward_fn=lambda parameters, collection: forward.landmark_fitting_forward(gnm_jnp=g_jx, parameters=parameters, collection=collection),
        losses=face_losses.build_face_loss(gnm_np=g_np), verbose=False)
    obs, par = run([pnp_initializer.GNMPnPInitializer(gnm_np=g_np), fit], state.pop(n))
    out = forward.landmark_fitting_forward(parameters=par, collection=obs, gnm_jnp=g_jx)
    verts = np.asarray(out.gnm_output.vertices)[0, :, 0]
    pix = np.asarray(out.camera.project(out.gnm_output.vertices))[0, :, 0]
    want, got = np.asarray(obs.points)[0, :, 0], np.asarray(out.landmarks_2d)[0, :, 0]
    err = np.linalg.norm(want - got, axis=-1).mean(-1)
    ident = np.asarray(par.gnm.identity.value).reshape(-1, g_np.identity_dim)[0]
    neutral = g_np(identity=ident)
    np.savez_compressed(root / "fit" / f"{n}.npz", panels=np.stack(views[n]), posed=verts, pixels=pix, neutral=neutral, identity=ident,
                        expression=np.asarray(par.gnm.expression.value).reshape(-1, g_np.expression_dim), rotations=np.asarray(par.gnm.rotations.value).reshape(3, -1, 3),
                        translation=np.asarray(par.gnm.translation.value).reshape(-1, 3), landmarks=want, fitted=got)
    say(f"{n}: landmark error {err.round(2)} px, head height {np.ptp(neutral[:, 1]):.3f} m")
    del fit, obs, par, out; jax.clear_caches(); gc.collect()
