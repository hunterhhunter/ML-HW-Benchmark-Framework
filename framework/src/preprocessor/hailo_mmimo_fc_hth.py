def preprocess_hailo_mmimo_fc_hth(inputs):
    return {
        name: sample.reshape(1, 1, 256)
        for name, sample in inputs.items()
    }
