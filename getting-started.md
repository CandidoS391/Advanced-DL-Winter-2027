# Getting Started

## 1. Introduction
This file serves to introduce participants to the tech stack that will be used constantly throughout the project timeline, and will also demonstrate how to set it up. Please note that whilst this file focuses on the preferred tech stack (i.e Kaggle, Python, etc), participants are still very much welcomed to use their own separate environments or tools to help develop the project, if they so choose to use. That being said, the project leads will use this preferred setup during meetings and other demonstrations.

## 2. Setting Up Your Development Environment

### Kaggle (Recommended)
For this project, the project leads will be using a platform called Kaggle, which is a completely free and browser-based AI/data science platform similar to Google Colab. More importantly, Kaggle offers more computing power for what we are doing without needing to pay compared to Colab, with Kaggle offering access to two Tesla T4 GPUs for 30 hours per week. With that being said, here's how to set up your own Kaggle account.

<ins>**Steps to setting up Kaggle**</ins>
1. Visit the Kaggle website [here](https://www.kaggle.com/).
2. Sign up using your email/Google account and go through any email verification steps. It should also be stated that you should preferably use a personal account when signing up so that your work won't be deleted when you leave UCR.
3. Once logged on, go to your settings page and verify your phone number. This is essential to getting access to those complimentary GPUs. In terms of identity verification, you **do not** have to take part in that in terms of this project.

### Alternative Environments
As mentioned earlier and in other areas, if you already have a notebook developmental setup that you know how to work through, you are more than welcomed to use it instead of Kaggle. Some alternatives include:
- Google Colab
- Lightning AI
- JupyterLab
- Visual Studio Code

Those who are using alternative environments should ensure that they have access to Python, PyTorch, and any additional libraries required by the instructional materials.

Since workshop materials will primarily be developed and tested on Kaggle, those using alternative environments may need to adjust to package installations, dataset paths, hardware configurations, and other environment-specific settings. While project leads will make reasonable efforts to assist participants, comprehensive technical support for every alternative environment cannot be guaranteed.

Finally, whilst some of the alternative environments listed above may contain paid add-ons such as subscriptions or GPU rentals, you are **not** expected or required to purchase those add-ons or any other hardware to participate in this project.

## 3. Your First Notebook

### Creating a Notebook

1. Sign in to Kaggle and open the [Code page](https://www.kaggle.com/code).
2. Create a new Python notebook and give it a descriptive name.
3. Run a code cell containing `print("Hello, deep learning!")`.
4. Add a Markdown cell to record your notes and observations.

Save a version after making changes, and confirm that you can reopen your saved work. See the [Kaggle notebook documentation](https://www.kaggle.com/docs/notebooks) for more information. The introductory checks below work on a CPU; a GPU is not required.

### Verifying your Environment

Run this cell to check Python, PyTorch, and the selected device:

```python
import sys
import torch

print("Python:", sys.version)
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
x = torch.tensor([1.0, 2.0, 3.0], device=device)
print("Tensor:", x)
print("Shape:", x.shape)
print("Device:", x.device)
```

A `False` result for CUDA availability is fine when using a CPU. Choosing a device here does not automatically move future tensors or models onto it.

### Running your First Experiment

Try comparing some predictions with target values:

```python
inputs = torch.tensor([1.0, 2.0, 3.0], device=device)
targets = 2.0 * inputs

weight = 1.0
predictions = weight * inputs
loss = torch.mean((predictions - targets) ** 2)

print("Predictions:", predictions)
print("Targets:", targets)
print("Mean squared error:", loss.item())
```

Change `weight` to `2.0`, rerun the cell, and record how the predictions and error change. This is a manual experiment; automatic training will be introduced during the project.

## 4. Navigating the Repository

This GitHub repository will serve as the central location for instructional materials, supplementary resources, interactive notebooks, and independent project guidance. You are encouraged to familiarize yourself with the repository's organization and refer to it throughout the project.

### Workshop Materials

The repository is organized into the following files and directories:

| File or Directory | Description |
|---|---|
| `README.md` | Project overview, prerequisites, schedule, expectations, and general project information. |
| `getting-started.md` | Instructions for setting up a development environment, accessing workshop materials, and getting started with the project. |
| `slides/` | Presentation slides used during instructional sessions. |
| `notebooks/` | Interactive Jupyter notebooks containing demonstrations, implementations, and experiments. |
| `resources/` | Supplementary mathematical references, programming resources, and additional learning materials. |
| `challenges/` | Optional exercises and experimental challenges intended to reinforce concepts introduced during instructional sessions. |
| `reports/` | Guidelines, templates, and examples for documenting independent projects and experimental results. |

Workshop materials will be made available throughout the project as relevant topics are introduced. Participants are encouraged to revisit previously released materials whenever necessary.

Supplementary resources, challenges, and report-writing materials are intended to support participants' learning and are not mandatory assignments unless explicitly stated otherwise.

### Opening Workshop Notebooks

1. Find the relevant `.ipynb` file in the [notebooks directory](notebooks/) and preview its instructions on GitHub.
2. Download the raw notebook file and use Kaggle's notebook import option to open your own copy. If a Kaggle link is provided instead, open it and create an editable copy.
3. Check the notebook's instructions for required data sources and accelerator settings.
4. Run the cells from top to bottom, then save your own version.

Your copy is separate from the GitHub original and will not automatically receive later changes. Check the repository for updates before each meeting.

## 5. Troubleshooting and Getting Help

| Issue | First step to try |
|---|---|
| A variable is undefined | Run the earlier cells that create it. After restarting, rerun the notebook from the beginning. |
| PyTorch cannot be imported | Check that the intended Python environment is active and that PyTorch is installed there. |
| CUDA is unavailable | Check accelerator settings and account access. The introductory examples above also work on a CPU. |
| A dataset cannot be found | Check the attached or downloaded data and the path used in your code. |
| GPU memory runs out | Try a smaller batch size. Save your work before restarting the session, then rerun the setup cells. |

If you are still stuck, ask in the ACM DAS Discord or contact a project lead. Include the failing cell, the error message, your environment, and what you have already tried. Do not include passwords, API keys, or other private account information.

## 6. Next Steps
Once you have set up your developmental environment and familiarized yourself with the repository, you are now officially ready to participate in the project! For now, you are encouraged to
- Refer to the [main README](https://github.com/CandidoS391/Advanced-DL-Winter-2027) for project information, expectations, and scheduling updates.
- Access the instructional materials in the slides and notebooks directories as they become available.
- Consult the resources directory when encouraging unfamiliar mathematical/computational concepts.
- Explore the optional challenges as relevant topics are introduced.

You are not expected or required to work through instructional materials or supplementary resources in advance. These materials are intended to support learning throughout the project and may be explored at your individual pace.

Good luck and we look forward to exploring the science of deep learning with you!

