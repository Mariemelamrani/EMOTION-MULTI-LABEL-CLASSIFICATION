# Multi-Label Emotion Classification

Un système de classification multi-label des émotions dans les textes utilisant BERT et PyTorch.

## Description

Ce projet implémente un modèle de deep learning capable de détecter simultanément plusieurs émotions dans un même texte. Basé sur l'architecture BERT et l'attention mechanism, le système peut identifier jusqu'à 11 émotions différentes dans des tweets et autres textes courts.

## Émotions Classifiées

- **Colère** (Anger)
- **Anticipation** (Anticipation)
- **Dégoût** (Disgust)
- **Peur** (Fear)
- **Joie** (Joy)
- **Amour** (Love)
- **Optimisme** (Optimism)
- **Pessimisme** (Pessimism)
- **Tristesse** (Sadness)
- **Surprise** (Surprise)
- **Confiance** (Trust)

## Dataset

**Source** : SemEval 2018 (Task 1: Affect in Tweets)
- **Taille** : 6,838 échantillons d'entraînement - 886 échantillons de test
- **Format** : Textes annotés avec des labels multi-labels binaires

### Distribution des Émotions (Training Set)
- Dégoût : 17%
- Colère : 16.6%
- Joie : 16.2%
- Tristesse : 13.1%
- Optimisme : 12.9%
- Peur : 8.1%
- Anticipation : 6.4%
- Pessimisme : 5.2%
- Amour : 4.6%

## Architecture du Modèle

### Préprocessing
- Nettoyage des textes (URLs, mentions, caractères spéciaux)
- Tokenization avec BERT tokenizer
- Normalisation en minuscules
- Formatage pour l'entrée BERT

### Modèle Principal
```python
BERTClass(
    bert_model: bert-base-uncased
    dropout: 0.5
    linear_layer: 768 → 11
)