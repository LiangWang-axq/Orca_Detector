# -*- coding: utf-8 -*-

"""
Main file to run inference with a pretrained model for the Orca project.

W251 (Summer 2019) - Spyros Garyfallos, Ram Iyer, Mike Winton
Adapted for TensorFlow 2.10 / tf.keras (2026)
"""

import click
import datetime
import json
import numpy as np
import os
import pickle
import sys
import tensorflow as tf

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

import orca_params
import soundfile as sf
from database_parser import (
    _waveform_to_mel_spectrogram_segments,
    encode_labels,
    load_features,
    resolve_dataset_classes,
)
from tensorflow.keras.models import Sequential
from logreg_model import OrcaLogReg
from orca_params import DatasetType
from orca_utils import calculate_accuracies
from target_metadata import TargetMetadata
from vggish_model import OrcaVGGish

# Reduce TensorFlow verbosity
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

RUN_TIMESTAMP = datetime.datetime.now().isoformat('-').replace(':', '-')


def default_weights_path(model_name):
    """Return the default trained-weights path for a model name."""
    default_profile = getattr(orca_params, 'DEFAULT_WEIGHT_PRESET', 'fish_only')
    return os.path.join(orca_params.OUTPUT_PATH,
                        model_name,
                        f'weights.best.{default_profile}.hdf5')


def default_label_encoder_path():
    """Return the default profile-specific label encoder path."""
    default_profile = getattr(orca_params, 'DEFAULT_WEIGHT_PRESET', 'fish_only')
    return os.path.join(orca_params.OUTPUT_PATH,
                        f'label_encoder_latest.{default_profile}.p')


def format_top_k_predictions(probabilities, encoder, metadata, top_k=3):
    """Format the highest-probability classes with target metadata."""
    probabilities = np.asarray(probabilities, dtype=float)
    if probabilities.ndim != 1:
        raise ValueError('probabilities must be a 1D array or list.')

    classes = np.asarray(encoder.classes_)
    if probabilities.shape[0] != classes.shape[0]:
        raise ValueError('probabilities length must match encoder classes.')

    top_k = int(top_k)
    if top_k < 1:
        raise ValueError('top_k must be at least 1.')

    limit = min(top_k, probabilities.shape[0])
    top_indices = np.argsort(probabilities)[::-1][:limit]

    formatted = []
    for index in top_indices:
        label = str(classes[index])
        target = metadata.resolve(label)
        formatted.append({
            'label': target['label'],
            'display_name': target['display_name'],
            'target_type': target['target_type'],
            'target_type_name': target['target_type_name'],
            'probability': round(float(probabilities[index]), 6),
        })

    return formatted


def extract_file_features(audio_path):
    """Extract model-ready mel spectrogram features from a single wav file."""
    if not os.path.isfile(audio_path):
        raise ValueError(f'Audio file does not exist: {audio_path}')

    if os.path.splitext(audio_path)[1].lower() != '.wav':
        raise ValueError('Only .wav audio files are supported.')

    try:
        data, sample_rate = sf.read(audio_path)
    except Exception as exc:
        raise ValueError(f'Could not read wav audio file: {exc}') from exc

    spectrogram_segments = _waveform_to_mel_spectrogram_segments(
        data, sample_rate)

    if spectrogram_segments.shape[0] == 0:
        raise ValueError(
            'Audio file is too short to extract mel spectrogram features.')

    return np.expand_dims(spectrogram_segments[0], axis=(0, 3))


def predict_audio_file(model_name,
                       audio_path,
                       label_encoder_path,
                       weights_path,
                       top_k=3):
    """Run model prediction for a single wav file and return top-k metadata."""
    features = extract_file_features(audio_path)
    model, encoder = create_network(model_name,
                                    label_encoder_path,
                                    weights_path)
    results = model.predict(x=features,
                            batch_size=orca_params.BATCH_SIZE,
                            verbose=0)

    probabilities = np.asarray(results, dtype=float)
    if probabilities.ndim == 2:
        if probabilities.shape[0] != 1:
            raise ValueError(
                'Model prediction must return exactly one prediction row '
                'for a single audio file.')
        probabilities = probabilities[0]
    elif probabilities.ndim != 1:
        raise ValueError(
            'Model prediction must return shape (classes,) or (1, classes).')

    metadata = TargetMetadata(orca_params.TARGET_LABELS_PATH)
    return {
        'filename': os.path.basename(audio_path),
        'model_name': model_name,
        'top_k': format_top_k_predictions(probabilities,
                                          encoder,
                                          metadata,
                                          top_k=top_k),
    }


def create_network(model_name, encoder_path, weights_path):
    """ 
    Instantiate trained model from given weights and label encoder.
    Create the output shape based on num_classes of the saved encoder.
    """
    
    # load trained LabelEncoder and encode test set labels
    if not os.path.isfile(encoder_path):
        raise ValueError(f'Label encoder not found: {encoder_path}')

    with open(encoder_path, 'rb') as f:
        print(f'Loading trained LabelEncoder from {encoder_path}')
        encoder = pickle.load(f)
    num_classes = len(encoder.classes_)

    if model_name == 'vggish':
        model = OrcaVGGish(load_weights=True,
                           weights=weights_path,
                           out_dim=num_classes,
                           pooling='avg').get_model()
    elif model_name == 'logreg':
        model = OrcaLogReg(load_weights=True,
                           weights=weights_path,
                           out_dim=num_classes).get_model()
    else:
        raise Exception('No model specified.  Use `--model-name` arg.')

    return model, encoder

@click.command(help="Performs inference.",
               epilog=orca_params.EPILOGUE)
@click.option('--model-name',
              help='Specify the model name to use.',
              default=orca_params.DEFAULT_MODEL_NAME,
              show_default=True,
              type=click.Choice(
                  choices=orca_params.MODEL_NAMES))
@click.option('--label-encoder-path',
              help='Specify the label encoder path to use.', 
              default=default_label_encoder_path, 
              show_default=True)
@click.option('--weights-path',
              help='Specify the weights path to use.', 
              default=None,
              show_default='results/<model-name>/weights.best.<profile>.hdf5')
@click.option('--weight-profile',
              help='Select the dataset profile used by the trained weights.',
              default=orca_params.DEFAULT_WEIGHT_PRESET,
              show_default=True,
              type=click.Choice(orca_params.WEIGHT_PROFILE_NAMES))
@click.option('--predict-only',
              help='Run inference for unlabeled audio.',
              show_default=True,
              is_flag=True,
              default=False)
def infer(model_name, label_encoder_path, weights_path, weight_profile, predict_only):
    if weights_path is None:
        weights_path = default_weights_path(model_name)

    print(f'TensorFlow version: {tf.__version__}')
    print(f'Keras version: {tf.keras.__version__}')

    # load the dataset features and labels from disk.
    if not predict_only:
        remove_classes, other_classes = resolve_dataset_classes(weight_profile)
        test_features, test_labels = load_features(
            orca_params.DATA_PATH, DatasetType.TEST,
            remove_classes=remove_classes,
            other_classes=other_classes)
    else:
        # TODO: handle cases where we have features but no labels
        pass

    # instantiate model and load weights
    model, encoder = create_network(model_name,
                                    label_encoder_path,
                                    weights_path)

    test_labels = encode_labels(test_labels, encoder)

    results = model.predict(x=test_features,
                            batch_size=orca_params.BATCH_SIZE,
                            verbose=1)

    print(f'Labels predicted for {len(test_features)} samples')

    if not predict_only:
        # calculate classification metrics
        pred_labels = np.argmax(results, axis=1)
        true_labels = np.argmax(test_labels, axis=1)
        calculate_accuracies(pred_labels,
                             true_labels,
                             run_timestamp=RUN_TIMESTAMP)
    else:
        pred_labels = np.argmax(results, axis=1)
        # TODO: do something with predictions on unlabeled audio


@click.command(help="Predicts labels for a single wav file.",
               epilog=orca_params.EPILOGUE)
@click.option('--model-name',
              help='Specify the model name to use.',
              default=orca_params.DEFAULT_MODEL_NAME,
              show_default=True,
              type=click.Choice(
                  choices=orca_params.MODEL_NAMES))
@click.option('--audio-path',
              help='Specify the wav audio file path to predict.',
              required=True)
@click.option('--label-encoder-path',
              help='Specify the label encoder path to use.',
              default=default_label_encoder_path,
              show_default=True)
@click.option('--weights-path',
              help='Specify the weights path to use.',
              default=None,
              show_default='results/<model-name>/weights.best.<profile>.hdf5')
@click.option('--top-k',
              help='Number of predictions to return.',
              default=3,
              show_default=True,
              type=click.IntRange(min=1))
def predict_file(model_name,
                 audio_path,
                 label_encoder_path,
                 weights_path,
                 top_k):
    if weights_path is None:
        weights_path = default_weights_path(model_name)

    try:
        result = predict_audio_file(model_name,
                                    audio_path,
                                    label_encoder_path,
                                    weights_path,
                                    top_k=top_k)
    except Exception as exc:
        raise click.ClickException(str(exc))

    click.echo(json.dumps(result, ensure_ascii=False, indent=2))
