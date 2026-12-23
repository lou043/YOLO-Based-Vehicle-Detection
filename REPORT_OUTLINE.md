# Report outline (replace every bracketed item with your own evidence)

## Title

Robustness, Interpretability, and Ethical Risk Analysis of YOLO-Based Vehicle Detection in Traffic Scenes

## Abstract

State the task, dataset, model, three experimental configurations, clean mAP@0.5, the largest robustness decline, the main Grad-CAM observation, and the practical safety implication. Use only values from your generated CSV files.

## 1. Introduction

Explain why vehicle detection matters in traffic monitoring and why accuracy alone is insufficient. State the research questions:

1. Which training configuration performs best on the clean validation set?
2. How much does performance degrade under noise, fog, and low brightness?
3. Does the model focus on vehicles or potentially misleading background context?

## 2. Related Work

Briefly introduce one-stage object detection, YOLO, mAP, adversarial/appearance robustness, and visual explanation methods. Cite the original YOLO/Ultralytics documentation and the dataset paper or official dataset source you actually used.

## 3. Experimental Design

Describe dataset classes, split, label format, image size, seed, hardware, software versions, model checkpoint, epoch count, batch size, and the three hyperparameter settings. Explain that all runs share the same validation split.

## 4. Results and Analysis

### 4.1 Baseline and hyperparameters

Insert `hyperparameter_comparison.csv` as a table. Include precision, recall, mAP@0.5, mAP@0.5:0.95, and final box loss. Include the loss/metric plots from `runs/detect/*/results.png`.

### 4.2 Error analysis

Discuss the confusion matrix and at least five validation examples. Categorize errors as small objects, occlusion, truncation, unusual viewpoint, similar vehicle classes, and background clutter where applicable.

### 4.3 Robustness

Insert `robustness_metrics.csv`. Report absolute decline and relative decline for each perturbation. Explain which condition is most dangerous operationally and why a small global mAP change could still hide severe failures in specific classes or locations.

### 4.4 Interpretability

Insert Grad-CAM examples. For each image, compare the heatmap with the annotated vehicle box. State whether activation is concentrated inside the object, around its boundary, or on background cues. Treat Grad-CAM as evidence for inspection, not proof of causal reasoning.

## 5. AI Ethics and Safety

Discuss surveillance privacy, consent, data retention, access control, demographic/geographic bias, false negatives near vulnerable road users, false positives that trigger unnecessary interventions, human oversight, uncertainty thresholds, incident logging, and limits on deployment. Explain that the system should support a trained operator rather than make unreviewed safety-critical decisions.

## 6. Limitations and Future Work

Mention dataset size, domain shift, lack of night/rain/occlusion coverage if applicable, approximate Grad-CAM interpretation, no formal adversarial robustness guarantee, and the need for class-wise and scenario-specific testing.

## 7. Conclusion

Answer the three research questions directly using your measured values. End with a deployment recommendation conditioned on robustness and human oversight rather than clean-set accuracy alone.

## Appendix

Include the command lines used, environment versions, class names, and a link or description of the code package. Do not include the full dataset or model weights.
