# Visual meshes of this robot

The files `meshes/visual_*.obj` are derived from `hello_robot_stretch/stretch.xml` of
https://github.com/google-deepmind/mujoco_menagerie at commit `526cc497b73413ecd990200b926be9357c6e6b26`,
licence BSD-3-Clause-Clear (copy in `VISUALS_LICENSE`).

Changes made by `tools/import_robot_visuals.py`: meshes of one link and colour merged, moved into
this model's link frames, simplified from 140547 to 28245 vertices, written without normals, texture
coordinates or materials (one colour per mesh, in `visuals.json`).

Everything else in this folder comes from upstream Assistive Gym's URDF (see `stretch.xml`).
