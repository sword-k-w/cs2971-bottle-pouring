"""Backward-compatible CLI. New callers should use grasp.real_grasp_controller."""
from .real_grasp_controller import X1RealGraspController, main

if __name__ == "__main__":
    main()
