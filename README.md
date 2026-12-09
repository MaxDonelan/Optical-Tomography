### Optical Tomography

![Animation of calculated Phi from many initial light source positions](./images/test_phi/animation/animation.gif)

This repository holds code for implementing the forward problem of optical tomography. That is to say, it holds the code to simulate the propagation of light in a medium given initial optical properties and light sources.

Currently, this implementation is for the time-invariant case with Dirichlet boundary conditions. We use a finite element method (FEM) to approximate the forward operator, initial sources, and resulting $\Phi$.

### File details

- [model_region.py](src/optical-tomography/model_region.py) contains the code to model the default absorption and scattering functions we consider, as well as functions to plot a function on the circular region.
- [mesh_creation.py](src/optical-tomography/mesh_creation.py) contains the `Mesh` and `CircularMesh` classes, which we use to store the FEM mesh. In addition, it has functions to plot the mesh.
- [matrix_assembly.py](src/optical-tomography/matrix_assembly.py) contains the bulk of the computational code which calculates the element matrices and assembles them into the global matrices.
- [forward.py](src/optical-tomography/forward.py) contains the code to run the forward problem (inverting the global matrices and multiplying by the sources to obtain $\Phi$), utilizing the functions and classes defined in the other three files.
- [experimenting.pynb](src/optical-tomography/experimenting.pynb) contains a variety of experiments calculating $\Phi$ from different initial absorption and scattering functions.
