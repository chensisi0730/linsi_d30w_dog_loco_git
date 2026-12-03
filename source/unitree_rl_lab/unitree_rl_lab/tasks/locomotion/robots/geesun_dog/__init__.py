"""Geesun dog locomotion tasks.

Each asset variant lives in its own sub-package with a *standalone* task definition:

- ``lingsi_d30w`` -> ``Unitree-GeesunDog-LingsiD30W-Rough-Teacher`` /
  ``Unitree-GeesunDog-LingsiD30W-Rough-Blind-Distill`` (D30W wheel-legged teacher-student).

Shared pieces (URDF -> USD conversion, actuator models, articulation cfg) live in
``unitree_rl_lab.assets.robots.unitree``; everything task-level (terrain, rewards, curriculum,
actions, observations) is per-variant. This package registers nothing itself - it only stays a
package so ``import_packages`` walks into the sub-packages.
"""
