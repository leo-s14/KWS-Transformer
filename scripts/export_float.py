#!/usr/bin/env python3

""" Save a trained KWT model's float weights and software-processed audio. 

Read main() first: load the checkpoint, process WAV files, then save the results.
No quantization or hardware simulation happens in this script.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import wave

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read_wav(path, sample_rate, sample_count):
    """Read mono PCM16 audio, resize it to two seconds and add a batch dimension."""
    with wave.open(str(path), 'rb') as audio_file:
        audio_format = (audio_file.getnchannels(), audio_file.getsampwidth(),
                        audio_file.getframerate(), audio_file.getcomptype())
        if audio_format != (1, 2, sample_rate, 'NONE'):
            raise ValueError(f'{path}: requires mono 16-bit PCM at {sample_rate} Hz')
        raw_audio = audio_file.readframes(audio_file.getnframes())

    audio = np.frombuffer(raw_audio, dtype='<i2').astype(np.float32)
    audio = audio / 32768  # Convert signed 16-bit samples to roughly -1..+1.
    audio = audio[:sample_count]
    if len(audio) < sample_count:
        audio = np.pad(audio, (0, sample_count - len(audio)))
    return audio[None, :]  # Model input shape: [1 clip, 32000 samples].


def collect_parameters(transformer, classifier):
    """Give every learned weight a readable name for the saved NPZ file."""
    parameters = {
        'embedding/weight': transformer.patch_proj.kernel,
        'embedding/bias': transformer.patch_proj.bias,
        'position/embedding': transformer.pos_emb,
    }
    for encoder_number, encoder in enumerate(transformer.enc_layers, start=1):
        prefix = f'encoder_{encoder_number}'
        attention_layers = {
            'wq': encoder.att.query_dense,
            'wk': encoder.att.key_dense,
            'wv': encoder.att.value_dense,
            'wo': encoder.att.combine_heads,
        }
        for name, layer in attention_layers.items():
            if layer.use_bias:
                raise ValueError('this export profile supports bias-free attention projections')
            parameters[f'{prefix}/attention/{name}'] = layer.kernel

        # The FFN contains Dense -> GELU -> Dense, so its weight layers are 0 and 2.
        ffn_layers = [encoder.ffn.layers[0], encoder.ffn.layers[2]]
        for layer_number, layer in enumerate(ffn_layers, start=1):
            if layer.bias is None:
                raise ValueError('expected FFN biases in this export profile')
            parameters[f'{prefix}/ffn/w{layer_number}'] = layer.kernel
            parameters[f'{prefix}/ffn/b{layer_number}'] = layer.bias

        for layer_number, layer in enumerate([encoder.layernorm1, encoder.layernorm2], start=1):
            parameters[f'{prefix}/ln{layer_number}/gamma'] = layer.gamma
            parameters[f'{prefix}/ln{layer_number}/beta'] = layer.beta

    parameters['classifier/weight'] = classifier.kernel
    parameters['classifier/bias'] = classifier.bias
    return parameters


def collect_intermediate_outputs(tf, model, transformer, classifier):
    """Expose the float calculations for later quantization and diagnostics."""
    outputs = {}

    # Software frontend: 198 frames -> pad to 200 -> 50 patches -> 50 tokens.
    outputs['log_mel'] = model.get_layer('speech_features').output
    padded_features = tf.pad(outputs['log_mel'], [[0, 0], [0, 2], [0, 0]])
    outputs['patches'] = tf.reshape(padded_features, [1, 50, 160])
    outputs['embedded'] = transformer.patch_proj(outputs['patches'])
    tokens = outputs['embedded'] + transformer.pos_emb
    outputs['tokens'] = tokens

    for encoder_number, encoder in enumerate(transformer.enc_layers, start=1):
        prefix = f'encoder_{encoder_number}/'
        outputs[prefix + 'input'] = tokens
        outputs[prefix + 'q'] = encoder.att.query_dense(tokens)
        outputs[prefix + 'k'] = encoder.att.key_dense(tokens)
        outputs[prefix + 'v'] = encoder.att.value_dense(tokens)

        # Attention, residual addition, then normalization.
        attention, _ = encoder.att(tokens)
        outputs[prefix + 'attention'] = attention
        normalized = encoder.layernorm1(tokens + attention)
        outputs[prefix + 'ln1'] = normalized

        # FFN, residual addition, then normalization.
        outputs[prefix + 'fc1'] = encoder.ffn.layers[0](normalized)
        outputs[prefix + 'gelu'] = encoder.ffn.layers[1](outputs[prefix + 'fc1'])
        outputs[prefix + 'fc2'] = encoder.ffn.layers[2](outputs[prefix + 'gelu'])
        tokens = encoder.layernorm2(normalized + outputs[prefix + 'fc2'])
        outputs[prefix + 'output'] = tokens

    outputs['pooled'] = tf.reduce_mean(tokens, axis=1)
    outputs['logits'] = classifier(outputs['pooled'])
    outputs['original_logits'] = model.outputs[0]  # Used to check our reconstruction.
    return outputs


def load_model(run_folder, checkpoint):
    """Rebuild the saved architecture and restore its trained weights."""
    sys.path.insert(0, str(ROOT))
    import tensorflow as tf
    # utils must load first because of the model registry in this repository.
    from kws_streaming.models import utils, kws_transformer
    from kws_streaming.models.transformer_utils import KWSTransformer

    saved_settings = json.loads((run_folder / 'flags.json').read_text())
    settings = SimpleNamespace(**saved_settings)  # KWT expects settings.name access.
    supported_settings = {
        'pooling': 'mean', 'attention_type': 'patch', 'num_layers': 2,
        'd_model': 32, 'heads': 4, 'mlp_dim': 64,
        'clip_duration_ms': 2000, 'sample_rate': 16000,
        'window_size_ms': 25.0, 'window_stride_ms': 10.0,
        'mel_num_bins': 40, 'dct_num_features': 0, 'patch_size': '4,40',
        'preprocess': 'raw', 'prenorm': 0, 'return_softmax': 0,
        'causal_data_frame_padding': 0, 'feature_type': 'mfcc_tf',
    }
    for name, expected in supported_settings.items():
        if getattr(settings, name, None) != expected:
            raise ValueError(f'unsupported mean-patch export profile: {name} must be {expected!r}')
    if settings.distill_teacher_json:
        raise ValueError('distilled checkpoints are not supported')

    # This checkpoint uses the older TensorFlow session API.
    tf.compat.v1.disable_eager_execution()
    tf.compat.v1.reset_default_graph()
    session = tf.compat.v1.Session()
    tf.compat.v1.keras.backend.set_session(session)
    tf.compat.v1.keras.backend.set_learning_phase(0)

    # Export ordinary inference, without training-time augmentation.
    settings.batch_size = 1
    settings.training = False
    settings.use_spec_augment = 0
    settings.use_spec_cutout = 0
    settings.sp_time_shift_ms = 0.0
    settings.sp_resample = 0.0
    model = kws_transformer.model(settings)
    transformer = None
    for layer in model.layers:
        if isinstance(layer, KWSTransformer):
            transformer = layer
            break
    if transformer is None:
        raise ValueError('model has no KWT transformer layer')
    status = model.load_weights(str(checkpoint))
    status.assert_existing_objects_matched()
    status.expect_partial()  # Optimizer state is not part of the exported model.
    if tuple(transformer.pos_emb.shape) != (1, 50, 32) or transformer.class_emb is not None:
        raise ValueError('expected exactly 50 audio tokens and no class token')

    classifier = model.layers[-1].layers[0]
    parameter_tensors = collect_parameters(transformer, classifier)
    intermediate_outputs = collect_intermediate_outputs(tf, model, transformer, classifier)
    parameters = session.run(parameter_tensors)
    parameter_count = sum(values.size for values in parameters.values())
    if parameter_count != model.count_params():
        raise ValueError('export parameter map does not cover the complete model')
    return tf, session, model, settings, parameters, intermediate_outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--checkpoint', choices=['best_weights', 'last_weights'], default='best_weights')
    parser.add_argument('--wav', type=Path, action='append', required=True,
                        help='repeat for mono PCM16, 16 kHz examples')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run_folder = args.run_dir.resolve()
    output_folder = args.output.resolve()
    if output_folder.exists():
        parser.error('output already exists; choose a new directory')

    # Step 1: Load the trained model and its labels.
    checkpoint = run_folder / args.checkpoint
    original_settings = json.loads((run_folder / 'flags.json').read_text())
    tf, session, model, settings, parameters, intermediate_outputs = load_model(run_folder, checkpoint)
    labels = (run_folder / 'labels.txt').read_text().splitlines()
    if len(labels) != settings.label_count:
        raise ValueError('labels.txt disagrees with classifier dimensions')

    # Step 2: Process each WAV and keep its float intermediate values.
    samples = []
    try:
        for wav_path in args.wav:
            audio = read_wav(wav_path, settings.sample_rate, settings.desired_samples)
            values = session.run(intermediate_outputs, {model.input: audio})
            original_logits = values.pop('original_logits')
            np.testing.assert_allclose(values['logits'], original_logits, atol=1e-5, rtol=1e-5)
            sample = {}
            for name, array in values.items():
                sample[name] = array[0]  # Remove the single-clip batch dimension.
            samples.append(sample)
    finally:
        session.close()

    # Step 3: Save weights, examples and the information needed to read them.
    output_folder.mkdir(parents=True)
    np.savez(output_folder / 'parameters.npz', **parameters)
    parameter_shapes = {}
    for name, array in parameters.items():
        parameter_shapes[name] = list(array.shape)
    metadata = {
        'format': 'kwt_float', 'format_version': 1, 'checkpoint': str(checkpoint),
        'tensorflow_version': tf.__version__, 'flags': original_settings, 'labels': labels,
        'parameters_file': 'parameters.npz', 'parameter_shapes': parameter_shapes,
        'token_boundary': 'log-Mel -> end padding -> patches -> float embedding+bias -> position',
        'samples': [], 'source_sha256': {}, 'bundle_sha256': {},
    }
    source_files = [run_folder / 'flags.json', run_folder / 'labels.txt', Path(str(checkpoint) + '.index')]
    source_files.extend(run_folder.glob(args.checkpoint + '.data-*'))
    for path in source_files:
        metadata['source_sha256'][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()

    for sample_number, wav_path in enumerate(args.wav):
        sample = samples[sample_number]
        filename = f'sample_{sample_number:03d}.npz'
        np.savez(output_folder / filename, **sample)
        shapes = {}
        for name, array in sample.items():
            shapes[name] = list(array.shape)
        metadata['samples'].append({
            'file': filename, 'name': f'{sample_number:03d}_{wav_path.stem}',
            'wav': str(wav_path.resolve()),
            'wav_sha256': hashlib.sha256(wav_path.read_bytes()).hexdigest(),
            'shapes': shapes,
        })
    for path in sorted(output_folder.glob('*.npz')):
        metadata['bundle_sha256'][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (output_folder / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    parameter_count = sum(array.size for array in parameters.values())
    print(f'Exported {parameter_count} float parameters and {len(samples)} examples to {output_folder}')


if __name__ == '__main__':
    main()
