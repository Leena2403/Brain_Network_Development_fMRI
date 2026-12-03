# How Brain Networks Change from Childhood to Adulthood (fMRI)

## About

I wanted to get my hands on a real neuroscience dataset and understand how brain imaging data actually works. This is a learning project. I built it step by step with the help of tutorials and AI tools, and learned a lot about brain regions and networks along the way :)

The question I started with: **can you tell a child's brain from an adult's just by looking at how its regions "talk" to each other?** And if yes, what changes?

## The data

I used a public fMRI dataset where children (3–12 years) and adults watched the same short Pixar film, *Partly Cloudy*, inside the scanner. I loaded an already-cleaned version of it through [nilearn](https://nilearn.github.io/), a Python library for brain imaging.

Dataset credit: Richardson et al. (2018), available on [OpenNeuro (ds000228)](https://openneuro.org/datasets/ds000228).

After removing people who moved too much in the scanner, I was left with **120 people: 88 children and 32 adults**.

## What I did

1. **Checked head motion.** Kids move a lot more in the scanner, and movement can create fake patterns in the data. So I measured how much each person moved and removed people who moved too much.
2. **Split the brain into regions.** I used a ready-made brain map (the MSDL atlas) that divides the brain into 39 regions, grouped into networks like the default mode network, attention and salience networks.
3. **Cleaned the signals.** I removed noise from movement and breathing/heartbeat, and kept only the slow changes in the signal, which is where brain-network activity shows up in fMRI.
4. **Measured connectivity.** For every pair of regions, I checked how much their signals go up and down together (correlation). This gives each person a "connectivity fingerprint".
5. **Compared kids and adults.** I looked at connections *within* the same network and *between* different networks.
6. **Trained a simple model.** A logistic regression that predicts child or adult from the fingerprint, tested on people it hasn't seen before (cross-validation).
7. **Checked it isn't just motion.** I compared it with a model that only uses head motion, and re-ran it after removing the effect of motion.

## What I found

### Children move more in the scanner

![Head motion by group and age](results/figures/01_motion.png)

Children's head motion is higher and much more spread out than adults'. The dashed line is the cut-off I used to remove people who moved too much.

### Adults' brain networks are more "tight-knit"

![Mean connectivity in children, adults, and the difference](results/figures/02_connectivity_matrices.png)

Each square shows how in sync two brain regions are (red = more in sync, blue = opposite). The red blocks along the diagonal are brain networks. Both groups have a similar overall layout, but in adults the networks are more tightly connected inside, and the default mode network separates more from attention-related regions.

![Within- and between-network connectivity](results/figures/02_within_between.png)

Adults have clearly stronger connections **within** networks, even after accounting for motion. The difference **between** networks is smaller and less clear.

### A simple model can tell children and adults apart

![Classification accuracy across models](results/figures/03_classification_accuracy.png)

Each dot is one test round. The dashed line is chance (50%).

- Using only head motion: about **64%**, so motion alone isn't enough.
- Using brain connectivity: about **94%**.
- After removing the effect of motion: still about **86%**.

So the model is picking up real differences in brain connectivity, not just who moved more.

### The mistakes make sense

![Model output vs. age](results/figures/04_prob_vs_age.png)

Only 4 out of 120 people were misclassified, and they were mostly near the age boundary: an older child and a few young adults. Among children, the model's "how adult does this brain look" score slowly goes up with age, even though the model was never told anyone's age.

## Limitations

- **No teenagers** in the data (it jumps from 12 to 18), so this compares two groups instead of showing gradual development. That also makes the task easier.
- **Small and unbalanced** sample: only 32 adults, and about 3 children for every adult.
- Many restless children were removed, so the children left are probably **calmer than typical**.
- People were **watching a film**, not resting, so some differences might come from how kids and adults watch, not just how their brains are wired.

## What I'd like to try next

- Test the same idea on a dataset that includes teenagers.
- Try the same "connectivity fingerprint" idea on EEG data.

## Project structure

```
Brain_Network_Development_fMRI/
├── notebooks/
│   ├── 01_dataset_exploration.ipynb   loading data, head-motion checks
│   ├── 02_exploratory_analysis.ipynb  connectivity and network comparisons
│   ├── 03_model_development.ipynb     child vs adult model
│   └── 04_error_analysis.ipynb        looking at the mistakes
├── src/                               helper code used by the notebooks
├── results/figures/                   all plots
└── requirements.txt
```

## How to run it

```bash
git clone https://github.com/Leena2403/Brain_Network_Development_fMRI.git
cd Brain_Network_Development_fMRI
pip install -r requirements.txt
jupyter notebook notebooks/
```

Run the notebooks in order (01 → 04). The first one downloads the data (around 900 MB).
