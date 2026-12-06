# OnionProbe

OnionProbe is a research framework for identifying candidate Sybil clusters in the Tor network. It is described in *OnionProbe: A Cascading Inference Framework for Uncovering Covert Sybil Clusters in Tor via Suspicious Relay Seeds*, accepted at ACM ASIACCS 2027.

The framework extracts features from relay configurations, uptime patterns, and bandwidth measurements. An Adversarial Boundary GAN (ABGAN) augments the training data for a detector that flags suspicious relays. The flagged relays then seed Tor circuit simulation and graph-based community detection, which identify candidate groups for further investigation.

This repository contains scripts for feature extraction (`feature/`) and relay detection (`detect/`).

## Contact

For the latest complete version of the code, including additional Tor circuit simulation components, please contact the first author, Junyi Liu, at <1325389290@qq.com>.
