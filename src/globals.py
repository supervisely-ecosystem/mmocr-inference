import os
import torch

from dotenv import load_dotenv

import supervisely as sly


ABSOLUTE_PATH = os.path.dirname(__file__)

# Reading .env files and creting an example of Supervisely API.
if sly.is_development:
    load_dotenv("local.env")
    load_dotenv(os.path.expanduser("~/supervisely.env"))
api: sly.Api = sly.Api.from_env()

TEAM_ID = sly.io.env.team_id()
WORKSPACE_ID = sly.io.env.workspace_id()
PROJECT_ID = sly.io.env.project_id()
DATASET_ID = sly.io.env.dataset_id(raise_not_found=False)

sly.logger.info(
    f"Team ID: {TEAM_ID}, Workspace ID: {WORKSPACE_ID}, "
    f"Project ID: {PROJECT_ID}, Dataset ID: {DATASET_ID}"
)

PROJECT_NAME = api.project.get_info_by_id(PROJECT_ID).name

# Names of the model, which will be used in inference.
# The recognizer must use the 90-character case-sensitive dictionary, otherwise uppercase
# text (serial numbers, plates, stamped codes) can only ever come back lowercased.
DET_MODEL = "DBNetpp"
REC_MODEL = "RobustScanner"
sly.logger.info(f"Detection model: {DET_MODEL}, recognition model: {REC_MODEL}")


def gpu_is_supported() -> bool:
    """Checks that this torch build has kernels for the GPU's architecture.

    A kernel built for sm_XY runs on any GPU of the same major version with minor >= Y,
    and PTX (compute_XY) is JIT-compiled for any GPU with capability >= XY.

    :return: True if the GPU can run this torch build's kernels.
    :rtype: bool
    """
    major, minor = torch.cuda.get_device_capability()
    capability = major * 10 + minor
    for arch in torch.cuda.get_arch_list():
        kind, _, version = arch.partition("_")
        if not version.isdigit():
            continue
        version = int(version)
        if kind == "sm" and version // 10 == major and version % 10 <= minor:
            return True
        if kind == "compute" and version <= capability:
            return True
    return False


# Automatically detect if CUDA is available and set the device.
if not torch.cuda.is_available():
    DEVICE = "cpu"
    sly.logger.info("GPU is not available. Using CPU.")
elif not gpu_is_supported():
    DEVICE = "cpu"
    sly.logger.warning(
        f"GPU {torch.cuda.get_device_name()} (sm_{''.join(map(str, torch.cuda.get_device_capability()))}) "
        f"is not supported by this torch build ({' '.join(torch.cuda.get_arch_list())}). Using CPU."
    )
else:
    DEVICE = "cuda"
    sly.logger.info(f"GPU is available. Using CUDA on {torch.cuda.get_device_name()}.")

BATCH_SIZE = 1
sly.logger.info(f"Device: {DEVICE}, batch size: {BATCH_SIZE}")

# Names of the tag and objects, which will be added to output project.
# Can be changed to any other names.
TAG_NAME = "ocr"
TAG_META = None
SCORE_TAG_NAME = "ocr_score"
SCORE_TAG_META = None
OBJECT_NAME = "text"
OBJECT_CLASS = sly.ObjClass(OBJECT_NAME, sly.Rectangle, [0, 255, 0])
OUTPUT_PROJECT_ID = None

TMP_DIR = os.path.join(ABSOLUTE_PATH, "tmp")
TMP_PROJECT_DIR = os.path.join(TMP_DIR, PROJECT_NAME)
os.makedirs(TMP_PROJECT_DIR, exist_ok=True)
sly.logger.debug(f"Temporary project directory was created: {TMP_PROJECT_DIR}")
