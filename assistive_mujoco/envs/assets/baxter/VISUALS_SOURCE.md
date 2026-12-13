# Visual meshes of this robot

The files `meshes/visual_*.obj` are derived from `robosuite/models/assets/robots/baxter/robot.xml` of
https://github.com/ARISE-Initiative/robosuite at commit `5ce6643f3092639d08f7b0f90ed1c6a84f50552c`,
licence MIT (copy in `VISUALS_LICENSE`).

Changes made by `tools/import_robot_visuals.py`: meshes of one link and colour merged, moved into
this model's link frames, simplified from 193136 to 23598 vertices, written without normals, texture
coordinates or materials (one colour per mesh, in `visuals.json`).

Everything else in this folder comes from upstream Assistive Gym's URDF (see `baxter.xml`).
