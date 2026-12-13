# Fiber Optic Shape Sensor

## Description

This repository contains work on our fiber optic shape sensor for 'ECE 382N: Tactile Sensing for Robotics' taught by Dr. Lillian Chin. Team members are Aidan Aalund, Alexa Aguilar Izquierdo, Phillip Bortolotti, and Hanna Nguyen.

| Sensor Diagram                     | Block Diagram                                  | Testbench                                      |
|:----------------------------------:|:----------------------------------------------:|:----------------------------------------------:|
| ![Sensor diagram](docs/bundle.png) | ![System block diagram](docs/system_block.png) | ![Sensing testbench picture](docs/sensor.JPEG) |

The sensor uses bend-loss intensity sensing of light to determine its shape given a displacement of the tip. Two datasets were collected to train a machine learning model to infer a shape given a set of readings. For more information, see `docs/paper.pdf`.

## Repository Structure

### Electrical Schematics and Datasheets (`hw`)

### Signal Sampling Firmware (`fw`)

### Data (collection, processing, and content) (`sw`)

### Other Materials (`docs`)
