# phonopy.yaml as written by Phonopy 4.8.1

Written by `Phonopy.save("phonopy.yaml", settings={"force_constants": False})`,
the call atomate2 0.1.5 makes in `generate_frequencies_eigenvectors`, for Si
(primitive fcc cell, a = 5.43 Å) with the BMD supercell matrix
[[-2, 2, 2], [2, -2, 2], [2, 2, -2]], `symprec = 1e-5`, `is_symmetry = True`
and a 0.01 Å displacement. The forces are zero (not from VASP); the file is used
only to check that the Methods evidence reader parses the real Phonopy format
(displacements with forces, supercell lattice and atoms).
