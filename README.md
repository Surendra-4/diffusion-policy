# Diffusion Policy on Push-T

This is Diffusion Policy (Chi et al.) trained on the Push-T task, in the version that works from the simulator's state instead of camera images. The policy looks at the last two states and denoises random noise into the next 16 moves for the pusher. In test.py it runs the first 8 of those moves, then plans again.

The dataset class, the UNet, the training loop and both evaluation scripts are in this repo. The only outside code is the Push-T simulator from the original Diffusion Policy project, which comes in as a git submodule.

I trained it for 1000 epochs and the training loss got down to 0.003879. There are two demo videos where the policy gets the T onto the target. There's no success rate, because test.py computes one but its output was never saved in the repo.

<p align="center">
  <img src="pusht_demo_hd.gif" width="384" alt="The policy pushing the gray T onto the green target in the Push-T simulator"><br>
  <sub>pusht_demo_hd.mp4 as a GIF. The red cross is where the policy is sending the pusher.</sub>
</p>

## What's in here

```
train.py            dataset, model, EMA and the training loop. Downloads the data on first run.
test.py             50-episode evaluation in the simulator, then renders pusht_demo_hd.mp4
video_test.py       quicker 5-episode check, renders pusht_demo.mp4
train.log           training run: fresh start, 300 epochs
train2.log          training run: resumed at epoch 1, cut off in epoch 401
train3.log          training run: fresh start, all 1000 epochs
pusht_demo.mp4      one episode from video_test.py, 96x96 at 10 fps
pusht_demo_hd.mp4   one episode from test.py, 192x192 at 20 fps
pusht_demo_hd.gif   the same episode as a 384x384 GIF, for this README
diffusion_policy/   git submodule with the original Diffusion Policy code, for the Push-T simulator
```

## How it works

The policy is a denoiser. During training, train.py takes a real 16-step chunk of actions from a demonstration and adds a random amount of Gaussian noise to it. The network's job is to predict that noise, given the two most recent states. At run time the eval scripts start from pure noise and remove it step by step with a DDIM sampler, conditioned on the current states. What comes out is a 16-step plan that looks like something from the demonstrations. The policy executes the start of that plan and then plans again from the new state.

The paper's case for predicting a chunk is that it keeps the motion consistent from step to step, and replanning every few steps lets the policy react to where the block actually ends up.

## The task and the data

Push-T is a 2D pushing task. A round pusher (the blue dot in the videos) has to shove a gray T-shaped block until it lines up with a green T-shaped target.

train.py trains on the Push-T demonstrations the Diffusion Policy authors published. On the first run it downloads pusht.zip from diffusion-policy.cs.columbia.edu and unpacks it into data/, which leaves a Zarr store at data/pusht/pusht_cchi_v7_replay.zarr. The zip gets deleted after that. The store holds 206 episodes and 25,650 steps in total. Episodes run from 49 to 246 steps.

The store also has a 96x96 image for every step, plus keypoints and contact counts. This code only reads state and action, so the image-based policy from the paper isn't here.

## Inputs, outputs and horizons

The observation is 5 numbers per step: pusher x, pusher y, block x, block y and block angle. Nothing in the code names the columns, and that order comes from the data itself. The first two columns follow the action closely. The last one runs from 0 to 2π, so it's an angle in radians. Positions sit roughly between 13 and 511.

The action is 2 numbers, the (x, y) point the pusher should move to next.

```
obs      (batch, 2, 5)    the two most recent states, oldest first
action   (batch, 16, 2)   16 pusher targets, starting at the current step
```

The policy sees 2 observations and predicts 16 actions. test.py executes the first 8 before asking for a new prediction, and video_test.py executes all 16.

A training sample is a window inside one episode, with the states at steps t-1 and t and the actions from t to t+15. Windows never cross an episode boundary and nothing gets padded, so an episode with L steps gives L - 16 samples. Over the whole dataset that's 22,354 samples. At batch size 256 that's 88 batches per epoch, which is the 88 in every progress bar in the logs.

States and actions are both min-max scaled to [-1, 1] per dimension, using the min and max over the whole dataset. Those four arrays go into both checkpoint files, and the eval scripts use them to scale observations on the way in and actions on the way out.

## The model

DiffusionUNet in train.py is a 1D UNet that convolves over the time axis of the action chunk. Its input is the noisy chunk, 16 steps with 2 channels. The output has the same shape and is the network's guess of the noise that was added.

The conditioning gets built first. The two observations are flattened to 10 numbers and go through a two-layer MLP with Mish. The diffusion timestep goes through a sinusoidal embedding and its own two-layer MLP. Both come out as 256-dimensional vectors and get added together, so every ResBlock sees one vector that says what the scene looks like and how noisy the input is.

```
input   noisy actions                 2 ch, 16 steps
d1      ResBlock 2 -> 256             16 steps
down1   conv, kernel 4, stride 2      16 -> 8 steps
d2      ResBlock 256 -> 512           8 steps
down2   conv, kernel 4, stride 2      8 -> 4 steps
mid     ResBlock 512 -> 512           4 steps
up1     transposed conv, stride 2     4 -> 8 steps, concat with d2 output (1024 ch)
u1      ResBlock 1024 -> 256          8 steps
up2     transposed conv, stride 2     8 -> 16 steps, concat with d1 output (512 ch)
u2      ResBlock 512 -> 256           16 steps
final   1x1 conv 256 -> 2             predicted noise, 2 ch, 16 steps
```

Each ResBlock starts with a kernel-3 conv, then GroupNorm with 8 groups and Mish. After that comes FiLM, then a second conv with its own GroupNorm and Mish. A residual connection adds the input back, through a 1x1 conv when the channel count changes. FiLM here is a linear layer that turns the conditioning vector into a scale and a shift per channel, applied as h * (1 + scale) + shift. That's the only place the observations and the timestep enter the convolutions. The whole network has 8,805,122 parameters.

## Training

```
loss          MSE between predicted and actual noise
optimizer     AdamW, lr 1e-4, weight decay 1e-6
batch size    256, shuffled, 88 batches per epoch
epochs        1000 (NUM_EPOCHS in train.py)
lr schedule   cosine, 500 warmup steps, over 88 x 1000 = 88,000 steps
EMA           decay 0.995, updated after every optimizer step
diffusion     DDPMScheduler, 100 timesteps, squaredcos_cap_v2, clip_sample=True
device        CUDA if available, otherwise CPU
```

Every sample in a batch gets its own random timestep, and add_noise mixes that much Gaussian noise into the normalized action chunk. The network has to predict that noise. Sampling at test time uses DDIMScheduler with the same 100-step squared-cosine schedule. DDIM can skip steps on a model trained this way, so test.py only runs 20 denoising steps per chunk. video_test.py runs all 100. train.py imports DDIMScheduler too but never uses it.

train.py writes checkpoint.pth after every epoch with the model, optimizer, LR scheduler, EMA weights, loss history and the normalization stats. If that file exists when you start, it resumes from it. best_model.pth holds the EMA weights plus the normalization stats, and it gets rewritten whenever an epoch's mean training loss beats the best so far. When training finishes, checkpoint.pth is copied to checkpoint_backup.pth.

## Evaluation

test.py and video_test.py both run the policy in the Push-T simulator, and the loop is the same. Keep the last two observations (at the start of an episode the first one is repeated), normalize them, start from Gaussian noise shaped like 16 actions and run the DDIM sampler. Un-normalize the result and send some of the actions to the env one by one before planning again. An episode ends when the env returns done, or at 300 steps. It counts as a success if its best reward goes above 0.9.

test.py is the one to use, and its header calls it the "FULL UPDATED EVALUATION CODE". It loads best_model.pth and runs 50 episodes. Each prediction gets 20 DDIM steps, and only the first 8 actions run before it predicts again. Actions get clipped to the range seen in the dataset before they go to the env. At the end it prints the average best reward and the success rate. Before it prints them, it plays one more episode and saves it as pusht_demo_hd.mp4, with every frame doubled to 192 pixels square, at 20 fps.

video_test.py is a quicker check. It runs 5 episodes with all 100 DDIM steps. Every predicted action gets executed before it replans, and nothing is clipped. It falls back to checkpoint.pth if best_model.pth is missing. As a sanity check it prints the mean of the first weight tensor after loading. Then it saves one episode as pusht_demo.mp4. That video stays at the env's native 96x96 and runs at 10 fps.

Both scripts patch pymunk before they create the env, because the env crashed without it (that's the "fix env crash" comment in test.py). The env calls pymunk.Space.add_collision_handler every time it resets, and pymunk 7 dropped that method. The patch puts it back, along with add_default_collision_handler if that exists, as a function that returns a dummy object. The function is called bulletproof_patch, which is a confident name for something that throws away the env's collision callback. The scripts only use obs, reward and done from env.step, so nothing in them reads what that callback would have done.

## What the logs show

All three logs are raw nohup output from train.py, with stderr redirected into the same file, so every tqdm redraw is in there. That's why they add up to about 20 MB. The loss is each epoch's mean training MSE on the noise. There's no validation set, and nothing in the logs measures whether the T ends up on the target.

| | train.log | train2.log | train3.log |
|---|---|---|---|
| Start | fresh | resumed at epoch 1 | fresh |
| Epochs in the log | 0 to 299, finished | 1 to 400, cut off in 401 | 0 to 999, finished |
| Loss, epoch 1 | 0.141617 | 0.135940 | 0.133351 |
| Loss, epoch 100 | 0.0254 | 0.0261 | 0.0259 |
| Loss, epoch 299 | 0.0121 | 0.0154 | 0.0151 |
| Loss, epoch 400 | | 0.0128 | 0.0124 |
| Loss, epoch 999 | | | 0.00415 |
| Lowest loss (epoch) | 0.011760 (291) | 0.012169 (399) | 0.003879 (950) |

The six-decimal numbers come from the "Best model saved" lines. The shorter ones are the value tqdm printed at the end of that epoch, rounded to three significant digits.

The first log is a fresh run that ends after epoch 299 with "Training finished." printed. That points to a 300-epoch setting at the time, and the current train.py says 1000.

The second log opens with "Resuming from Epoch 1", so it loaded a checkpoint saved after epoch 0. It gets through epoch 400 and then just stops partway into the next one, with no traceback and no "Training finished." line. Its epochs also got slower near the end, from about 20 seconds each to about 50.

The third log is a clean run of all 1000 epochs. Each epoch took 7 to 8 seconds, so the whole run was a bit over two hours. It's the only log that matches the current NUM_EPOCHS.

The repo doesn't say what changed between runs. The comments marked CHANGED in train.py and video_test.py show the normalization was switched to min-max at some point, but the logs don't say which runs came before that switch.

To pull the numbers out yourself:

```bash
tr '\r' '\n' < train3.log | grep -a 'Best model saved' | tail -3
tr '\r' '\n' < train3.log | grep -a '^Epoch 999: 100%'
```

## Demo videos

pusht_demo_hd.mp4 comes from test.py. That episode lasts 295 steps, so the env reported done 5 steps before the 300-step cap. pusht_demo.mp4 comes from video_test.py, and its episode ends at step 129. In the last frame of both, the gray T sits on the green target. They're single episodes, so they say nothing about how often the policy pulls it off. The repo also doesn't record which run's checkpoint made them.

## Setup and running

There's no requirements file. These are the packages the imports in train.py need:

```bash
git clone --recursive https://github.com/Surendra-4/diffusion-policy.git
cd diffusion-policy
pip install torch numpy zarr diffusers tqdm
```

zarr only gets imported inside the dataset class, so it's easy to miss. Everything reads and writes the current directory, so run the scripts from the repo root.

```bash
python train.py
```

The first run downloads and unpacks the dataset. It runs on a CPU too, but one epoch took about 7.5 minutes on a shared 16-core server, so the full 1000 epochs is a GPU job. If checkpoint.pth is already there, training resumes from it, so delete it when you want a fresh run. I ran training in the background with nohup, which is where the logs come from. The -u keeps the print lines in order with the progress bars.

```bash
nohup python -u train.py > train.log 2>&1 &
```

The eval scripts need a few more packages. gymnasium and matplotlib are imported without being used, but the imports still have to succeed, and imageio needs the ffmpeg plugin to write mp4. gym, pygame, shapely, OpenCV and scikit-image are for the simulator, which still uses the old gym package.

```bash
pip install gymnasium pymunk imageio imageio-ffmpeg matplotlib gym pygame shapely opencv-python-headless scikit-image
```

Then there's the simulator. test.py and video_test.py import diffusion_policy.env.pusht.pusht_env, which lives in the original Diffusion Policy repo. diffusion_policy/ is that repo as a git submodule, pinned to commit 5ba07ac, and the `--recursive` in the clone above fetches it. If you cloned without it, run `git submodule update --init`. The package inside has no `__init__.py`, so Python only finds it with the submodule folder on the path:

```bash
PYTHONPATH=diffusion_policy python test.py
PYTHONPATH=diffusion_policy python video_test.py
```

Both scripts also need a trained checkpoint in the current directory, and the repo doesn't ship one, so train first. This setup was checked in December 2026 on Python 3.12 with the newest packages from pip, by training one epoch and running test.py.

## Where it comes from

This follows Diffusion Policy by Chi et al. ([project page](https://diffusion-policy.cs.columbia.edu/)). The code says so directly in one place, the normalization comment in train.py, which describes min-max scaling to [-1, 1] "as used in the Diffusion Policy paper". The dataset comes from the paper's site and the simulator comes from the authors' code.

The method is theirs as well. The policy is a denoiser that outputs a whole chunk of future actions, conditioned on the last couple of observations through FiLM. It's trained with ordinary DDPM noise prediction, and at run time it executes part of each chunk before predicting the next one. Everything except the simulator is defined in this repo, and none of it imports from the authors' package.

## What's missing or rough

- No requirements file and no pinned versions. The only install hint in the repo is a commented-out `!pip install` line at the top of video_test.py, and it leaves out zarr. The dataset is a Zarr v2 store, and zarr 3.5 still reads it.
- No trained weights. .gitignore excludes *.pth, so you have to train before either eval script will run.
- No evaluation score anywhere. The logs only cover training. test.py prints a success rate, but no output from it was saved, and the history dict in train.py has "success" and "reward" lists that nothing ever fills.
- best_model.pth is picked by training loss. There's no validation split, so "best" means the epoch where the model's mean training loss was lowest, and what gets saved is the EMA weights from that epoch. Also, best_loss starts at infinity on every launch, so the first epoch after a resume always overwrites best_model.pth.
- Hardcoded paths and settings. The dataset path, checkpoint names, video names and every hyperparameter are constants inside the scripts, and there are no command-line arguments.
- No random seeds, so neither training nor evaluation repeats exactly.
- The model classes are copied into all three scripts. Change the UNet in train.py and you have to make the same change in test.py and video_test.py by hand.
- test.py prints its score after it renders the demo video. If the video writer fails, for example because imageio has no ffmpeg plugin, the 50 episodes you just ran end without a number.
- video_test.py calls torch.load without weights_only=False. The checkpoints store the normalization stats as numpy arrays, and recent PyTorch versions refuse to unpickle those by default, so the script can't load a checkpoint until you add the flag. train.py and test.py already pass it.
- The block angle goes in raw and gets min-max scaled like everything else. So an angle just above zero and one just below 2π land at opposite ends of the scaled range, even though they're nearly the same orientation.
- Notebook leftovers. test.py's header says "SINGLE CELL", and there are unused imports (DDIMScheduler and collections in train.py, gymnasium in both eval scripts, matplotlib in video_test.py).
