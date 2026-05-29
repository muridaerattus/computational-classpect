# computational-classpect

## Overview

This repository contains a collection of experiments aimed at deriving an interpretable, generalizable, psychological and literary typology system from the webcomic _Homestuck_. The code is largely generated using LLMs. This may be the one human-written file in the entire repository aside from occasional lines here and there.

Homestuck is a webcomic that has been analyzed many times for over a decade since its end in 2016, and during its seven-year run in 2009. Integral to the plot of the comic is a typology system, or a system of categorizing characters by their role in the story, called "Titling" or "Classpecting" by the fandom. Each player of the game _SBURB_ within the comic is granted a "Title" or "Classpect", composed of a Class and an Aspect. There are many theories about what a character's Title means. Assuming it is correlated to the character's actions throughout the story, this project attempts to derive a coherent system of Titling solely from the story of _Homestuck_ using computational linguistics.

### Hypotheses

Like all things, this project relies on a long list of assumptions. Some of these seem pretty ridiculous now that they're written down, honestly.

- The Title of a character, composed of a Class and Aspect, is correlated to the character's personality, actions, and "role within their story".
    - "role within story" is defined as how they interact with other characters and the events that happen to them.
    - Although "role in the story" may correlate with gender, caste, race, or other intrinsic properties, a character's Title is not determined by these properties.
- Both Classes and Aspects are evenly distributed across characters with random personalities and roles within their story.
- Characters of the same Class or same Aspect share more traits or have performed more similar actions within their story than characters of a different Class and Aspect.
- These traits and actions can be measured in a story using methods from computational linguistics, including large language models (LLMs).

Therefore, it is possible to construct a Title classifier given only the events and text of _Homestuck_.

## Methods

For each experiment, we use the 32 canon examples of "normal" Titles within the comic; the 8 human characters and 24 troll characters for which Titles were revealed within Homestuck. The two cherub characters were not included in the experiment, because they each hold a unique "Master Class" that falls outside the range of Classes for the other characters.

### classpect_classifier

This folder includes a bunch of stuff, but there were two main methods tried here.

#### Decision Trees

I generated descriptions of each character in Homestuck using an LLM. I then had the LLM handpick a set of features to extract from each description, and rate them all on a scale from 1 to 5. Train a decision tree to find arbitrary bounds to separate by Class and Aspect.

This got about 6% accuracy. That's less than random chance. That's expected, since there were only 2 or 3 examples for each Class and Aspect, and a decision tree needs many more.

#### DSPy Classifiers

I kept generating descriptions of each character in Homestuck using an LLM. I filtered for language that may give away the specific character to the LLM, such as their name or pesterhandle, or language that is not intrinsic to the character's personality, actions, or role in the story, such as blood caste, gender, or chosen weapon. I then used DSPy to find an optimal prompt and set of few-shot examples to create the best classpect classifier, and tested for this classifier methodology's robustness with k-fold validation, in this case, k=4.

There were some experiments that got up to 32% for Class and 39% for Aspect before I got better at filtering. I also started using a local LLM, Qwen 3.6-35B-A3B-GGUF quantized to 4 bits with less implicit knowledge of _Homestuck_, rather than Claude Haiku, which was intended to be similar in benchmark scores.

### source_analysis

The official Homestuck search page runs on a giant JSON file that I downloaded and immediately started doing analysis on. I parsed the JSON, split dialogue by character, and began attempting to extract features from the words of the dialogue itself using TF-IDF, and measured the similarity between characters' dialogue using embeddings from a Qwen3 embeddings model and T-SNE. This didn't give me a great classifier, but the T-SNE maps are neat, so I kept them in the repo, viewable in `source_analysis/generated/plots`.

### summary_analysis

I downloaded a fanmade dataset of descriptions of every single comic panel. I used these descriptions to count how many times a given event happens to a given character. For each Class and Aspect, I computed the centroid of the members' vectors to test whether a member of the Class or Aspect is more similar to its own group than others. I then trained logistic regression classifiers to predict Class and Aspect each from the event vector. Classifier was 3% accurate, below random chance, and similarity was inconsistent.

## Results and Conclusions

Either my hypothesis was disproven, or my methodology is flawed, or the LLMs aren't good enough. The strongest signal came from the first experiment, `classpect_classifier`, which has a strong risk of contamination because it was using generated descriptions that may include the character's name, which an LLM could recognize as a given classpect. Most of the classifiers were biased toward particular classes or aspects. These are remarked in the individual reports for each project.

There is little to no interpretable signal for Class or Aspect within the text and events of _Homestuck_. The choice of Class and Aspect of a given character is left fully to the author of the story.

## Instructions

You're on your own for this one. Take a coding agent with you. Good luck!