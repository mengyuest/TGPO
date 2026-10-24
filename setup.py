from setuptools import find_packages, setup

setup(
    name="tgpo",
    version="1.0.1",
    description="Temporal Grounded Policy Optimization for Signal Temporal Logic Tasks",
    packages=find_packages(),
    package_data={"tgpo": ["custom_envs/xmls/*.xml", "custom_envs/urdf/*.urdf", "custom_envs/urdf/*.dae"]},
)
