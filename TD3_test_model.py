# +   ++++++++++  ++  ++++++++++  ++  +++++++++++  +
# +    +++++++++  ++++  ++++++  +++++  +++++++++  ++
# +  ++  +++++++  +++++  ++++  +++++++  +++++++  +++
# +  +++   +++++  +++++++    ++++++++++  +++++   +++
# +  +++++  ++++  +++++++    +++++++++++  ++++  ++++
# +  +++++++  ++  +++++   +++  ++++++++++ +++  +++++
# +  ++++++++     ++++  ++++++  ++++++++++    ++++++
# +  ++++++++++   ++  ++++++++++  ++++++++   +++++++
# Copyright 2026 NXV https://nxv.fr
# License: CC BY-NC-SA 4.0
# https://creativecommons.org/licenses/by-nc-sa/4.0/

import gym
# Following instructions serve for gym/pybullet compatibility
import pybullet as p
from collections import UserDict
registry = UserDict(gym.envs.registration.registry)
registry.env_specs = gym.envs.registration.registry
gym.envs.registration.registry = registry
import pybullet_data
import pybullet_envs

from stable_baselines3 import TD3
import warnings
warnings.filterwarnings("ignore")

import torch

import numpy as np
np.bool8 = np.bool # For numpy compatibility

# To save the video as a gif image
from matplotlib import animation
import matplotlib.pyplot as plt

# Export as GIF
def save_frames_as_gif(frames, path='./', filename='animation.gif'):
    patch = plt.imshow(frames[0])
    plt.axis('off')
    def animate(i):
        patch.set_data(frames[i])
    anim = animation.FuncAnimation(plt.gcf(), animate, frames = len(frames), interval=50)
    anim.save(path + filename, writer='pillow', fps=60)

# Change the gym env 
ENV = "HalfCheetahBulletEnv-v0"

print("Start simulation!")
frames = []
env = gym.make(ENV, render="rgb_array")

# Load the model from ZIP file
model = TD3.load("best_model.zip")

# Run the test!
obs = env.reset()
for i in range(1000):
    action, _ = model.predict(obs)
    obs, _, _, _ = env.step(action)
    img = env.render(mode='rgb_array')
    frames.append(img)
    print("\rStep: " + str(i+1) + "/1000 done", end="")
env.close()

# Export as GIF
save_frames_as_gif(frames, filename='animation.gif')


