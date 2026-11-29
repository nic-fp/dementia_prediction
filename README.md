# Predicting dementia from audio clips of celebrities

This repository contains the work for my EoY project in AI in Healthcare. For this project, we were given the freedom to just build something we had never worked on before. I chose to build a Dementia predictor from audio data as this was a form of data I had never worked with before.

This project focused on predicting whether or not a speaker will be diagnosed with dementia. The dataset used in this project is DementiaNet, a collection of celebrity recordings up to fifteen years before their eventual diagnosis with dementia and a control set of recordings from celebrities with no history of dementia. Unlike prior works, this project focused on using audio data that was spontaneous, unscripted, and not in a controlled environment. I started by handengineering features and creating an XGBoost model which showcased promising results, nearly matching the DementiaNet benchmark. I then built a Convolutional Neural Network (CNN) to try to improve the accuracy of the predictions. This had poor results, likely due to the limited amount of data available relative to the potential feature space. I attempted to improve on this by finetuning a pre-trained audio model. Specifically, I compared Wav2Vec2 and HuBERT, two foundational models that have approximately 94M parameters each. Due to limited compute power, I had to significantly downsample and truncate the raw audio files; however, a finetuned Wav2Vec2 model was able to achieve 70% accuracy despite only being trained on the first 15 seconds of each audio clip.

See HRP_Project.pdf for a detailed description of the process and the results of the project. 

Powerpoint recording can be found at https://utexas.hosted.panopto.com/Panopto/Pages/Viewer.aspx?id=92299da7-7743-47dc-be7d-b51101020c18&start=0. Note that the audio in the .mp4 in the repository is slightly off. 

## Setup

Use uv to create the virtual environment and sync dependencies.

```bash
uv venv
uv sync
```

Download the data from the GitHub, https://github.com/shreyasgite/dementianet.

## XGBoost Usage

First, make the transcripts:

```bash
python make_transcripts.py
```

Then create the tabular data features.

```bash
python make_tabular_data.py
```

Finally, train the model.

```bash
python tabular_model.py
```

## CNN Usage

```bash
python cnn_model.py --duration=15 --batch_size=8 --learning_rate=.0002
```

- `--duration` is a flag that sets the duration to which all files are padded/truncated to.

## Finetuning Usage

```bash
python fine_tune_pretrained.py --model_name=wav2vec --in_colab --lr 3e-6 --num_epochs 20
```

```bash
python fine_tune_pretrained.py --model_name=wav2vec --eval --in_colab
```

Accepted model names are hubert, wav2vec, and wavlm.

- `--in_colab` is a flag that signals the training is being done in Google Colab and uses the correct file paths.
- `--train_classifier_only` is a flag that only trains the weights of the final classifier level. This had poor results in my testing. Future work involves making this a better classification head. The learning rate needs to be very small (~3e-6) when this flag isn't present.

---

Credit to https://github.com/shreyasgite/dementianet for all data. All data can be downloaded from this Github.