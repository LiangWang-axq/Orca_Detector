"""
Global parameters for the OrcaVGGish model.

W251 (Summer 2019) - Spyros Garyfallos, Ram Iyer, Mike Winton
Adapted for local Windows GPU training (2026)
"""

import os
from enum import IntEnum

# Click text

EPILOGUE = 'by Spyros Garyfallos, Ram Iyer, Mike Winton'


class DatasetType(IntEnum):
    """ Enumeration with the possible dataset types. """
    TRAIN = 0
    VALIDATE = 1
    TEST = 2


# Base project directory (auto-detect)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APP_DISPLAY_NAME = '水下目标声音分类识别系统'
APP_SHORT_NAME = 'UnderwaterTargetClassifier'
CONFIG_PATH = os.path.join(BASE_DIR, 'config')
TARGET_LABELS_PATH = os.path.join(CONFIG_PATH, 'target_labels.json')

# Paths adapted for local Windows training
DATA_PATH = os.path.join(BASE_DIR, 'datasets')
LIVE_FEED_PATH = os.path.join(BASE_DIR, 'data', 'live_feed')
POSITIVE_INPUT_PATH = os.path.join(BASE_DIR, 'data', 'positive_input')
DETECTIONS_PATH = os.path.join(BASE_DIR, 'results', 'detections')
OUTPUT_PATH = os.path.join(BASE_DIR, 'results')
WEIGHTS_DIR = os.path.join(BASE_DIR, 'vggish_weights')
WEIGHTS_PATH = os.path.join(BASE_DIR, 'vggish_weights', 'vggish_audioset_weights_without_fc2.h5')
WEIGHTS_PATH_TOP = os.path.join(BASE_DIR, 'vggish_weights', 'vggish_audioset_weights.h5')
BEST_WEIGHT_FILE_NAME = 'weights.best.hdf5'
TENSORBOARD_BASE_FOLDER = 'tensorboard'



# Classification params
OTHER_CLASS = 'Other'
OTHER_CLASSES = []
REMOVE_CLASSES = [#'BeardedSeal',  # (NEED TO UNDERSTAND)
                  'BlueWhale',  # 3 training samples
                  'CommersonsDolphin',  # 1 training sample
                  'FinlessPorpoise',  # 2 training samples
                  'GraySeal',  # 7 training samples
                  'HarbourSeal',  # 1 training sample
                  'HeavisidesDolphin',  # 14 training samples
                  'HoodedSeal',  # 2 training samples
                  'IrawaddyDolphin',  # 5 training samples
                  'JuanFernandezFurSeal',  # 4 training samples
                  #'LeopardSeal',  # (NEED TO UNDERSTAND)
                  'MinkeWhale',  # 24 training samples
                  'NewZealandFurSeal',  # 2 training samples
                  'RibbonSeal',  # 45 training samples
                  'RingedSeal',  # 46 training samples
                  'SeaOtter',  # 2 training samples
                  #'Short_FinnedPacificPilotWhale',  # (NEED TO UNDERSTAND)
                  'SpottedSeal',  # 22 training samples
                  'StellerSeaLion',  # 6 training samples
                  'TucuxiDolphin'  # 12 training samples
                 ]
DS3500_CLASSES = ['DS3500_A', 'DS3500_B', 'DS3500_C', 'DS3500_D', 'DS3500_E']

LOSS = 'categorical_crossentropy'
EPOCHS = 100
BATCH_SIZE = 64
MODEL_NAMES = ['vggish', 'logreg']
DEFAULT_MODEL_NAME = 'vggish'
TRAINING_PROFILES = {
    'fish_only': {
        'label': '鱼类-only',
        'description': '仅鱼类训练/测试结果',
        'remove_classes': REMOVE_CLASSES + DS3500_CLASSES,
        'weights_path': os.path.join(OUTPUT_PATH, 'vggish', 'weights.best.fish_only.hdf5'),
        'label_encoder_path': os.path.join(OUTPUT_PATH, 'label_encoder_latest.fish_only.p'),
        'report_path': os.path.join(OUTPUT_PATH, 'classification_report_fish_only.json'),
        'confusion_matrix_path': os.path.join(OUTPUT_PATH, 'confusion_matrix_fish_only.csv'),
    },
    'fish_vessel': {
        'label': '鱼类+船舶',
        'description': '鱼类+船舶训练/测试结果',
        'remove_classes': REMOVE_CLASSES,
        'weights_path': os.path.join(OUTPUT_PATH, 'vggish', 'weights.best.fish_vessel.hdf5'),
        'label_encoder_path': os.path.join(OUTPUT_PATH, 'label_encoder_latest.fish_vessel.p'),
        'report_path': os.path.join(OUTPUT_PATH, 'classification_report_fish_vessel.json'),
        'confusion_matrix_path': os.path.join(OUTPUT_PATH, 'confusion_matrix_fish_vessel.csv'),
    },
}
INFERENCE_PROFILES = {
    'fish_only': {
        'label': '鱼类-only',
        'description': '仅鱼类训练/测试结果',
        'weights_path': os.path.join(OUTPUT_PATH, 'vggish', '2026-06-15-13-51-56.765314', 'weights.best.hdf5'),
        'label_encoder_path': os.path.join(OUTPUT_PATH, 'label_encoder_2026-06-15-13-51-56.765314.p'),
        'report_path': os.path.join(OUTPUT_PATH, 'classification_report_2026-06-15-14-23-46.273558.json'),
        'confusion_matrix_path': os.path.join(OUTPUT_PATH, 'confusion_matrix_2026-06-15-14-23-46.273558.csv'),
    },
    'fish_vessel': {
        'label': '鱼类+船舶',
        'description': '鱼类+船舶训练/测试结果',
        'weights_path': os.path.join(OUTPUT_PATH, 'vggish', 'weights.best.balanced-20260621-191612.hdf5'),
        'label_encoder_path': os.path.join(OUTPUT_PATH, 'label_encoder_latest.balanced-20260621-191612.p'),
        'report_path': os.path.join(OUTPUT_PATH, 'classification_report_2026-06-21-19-56-40.076707.json'),
        'confusion_matrix_path': os.path.join(OUTPUT_PATH, 'confusion_matrix_2026-06-21-19-56-40.076707.csv'),
    },
}
DEFAULT_WEIGHT_PRESET = 'fish_only'
WEIGHT_PROFILE_NAMES = list(TRAINING_PROFILES.keys())

# Model training - VGGish params
OPTIMIZER = 'adam'
LEARNING_RATE = 0.001  # SGD default LR=0.01; Adam default LR=0.001
DROPOUT = 0.4
FINAL_DENSE_NODES = 256
L2_REG_RATE = 0.01  # used for all Dense and Conv2D layers

# Model training - LogReg params
LOGREG_OPTIMIZER = 'adam'
LOGREG_LEARNING_RATE = 0.005

# EarlyStopping
EARLY_STOPPING_PATIENCE = 10

# Mel spectrogram hyperparameters
FILE_MAX_SIZE_SECONDS = 10.00
FILE_SAMPLING_SIZE_SECONDS = 2.00  # split audio into 2-second segments
FILE_SAMPLING_SIZE_SECONDS = 0.98
DROPOUT = 0.4

# Live feed listener
LIVE_FEED_SEGMENT_SECONDS = 1
LIVE_FEED_SLEEP_SECONDS = 0
LIVE_FEED_ITERATION_SECONDS = 10
LIVE_FEED_MINIMUM_INFERENCE_PROBABILITY = 0.75
NOISE_CLASS = 'Noise'

# TODO: Verify this is fixed to this value
LIVE_FEED_SAMPLING_RATE = 48000

# Dictionary of stream base URLs; used in building stream links
ORCASOUND_STREAMS = {
    'OrcasoundLab': 'https://s3-us-west-2.amazonaws.com/streaming-orcasound-net/rpi_orcasound_lab',
    'BushPoint': 'https://s3-us-west-2.amazonaws.com/streaming-orcasound-net/rpi_bush_point',
    'PortTownsend': 'https://s3-us-west-2.amazonaws.com/streaming-orcasound-net/rpi_port_townsend'
}

ORCASOUND_STREAMS_NAMES = list(ORCASOUND_STREAMS.keys()) + ['All']
ORCASOUND_DEFAULT_STREAM_NAME = 'OrcasoundLab'

# These values affect mixing of live stream and positive samples
# TODO: consider dynamically determining these ratios.
MAMMAL_MIXING_VOLUME = 1.8  # Optimized for KillerWhale
ORCASOUND_MIXING_VOLUME = {
    'OrcasoundLab': 0.036,
    'BushPoint': 0.18,
    'PortTownsend': 0.036  # TODO: optimize this (new audio stream)
}
