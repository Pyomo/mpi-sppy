APIs
====

High-level
----------

For most developers, understanding the API for the high level classes is not
necessary except perhaps when they want to bypass the examples shared services.

EF class
^^^^^^^^

This class forms the extensive form and makes it available to send to a solver. It
also provides some methods to look at the solution.

.. automodule:: mpisppy.opt.ef
   :members:
   :undoc-members:
   :show-inheritance:



PH class
^^^^^^^^

This is the class for PH hub.

.. automodule:: mpisppy.opt.ph
   :members:
   :undoc-members:
   :show-inheritance:

L-shaped entry points
^^^^^^^^^^^^^^^^^^^^^

The distributed cut hub and single-rank master share the standard wheel
construction path. Cylinder declarations perform no model construction or
solves until the wheel runs. See :doc:`lshaped` for the user guide,
including explicit-master objective accounting and extension requirements.

Supporting modules live in ``mpisppy.utils.lshaped``. For example, import
``MasterModel`` from ``mpisppy.utils.lshaped.master`` for an explicit master
callback. mpi-sppy adds the grouped recourse variables and finalizes the objective.

.. autofunction:: mpisppy.utils.lshaped.prepare.lshaped_cylinders

.. autofunction:: mpisppy.opt.lshaped.solve_lshaped

Import the solve API and result type from ``mpisppy.opt.lshaped``.

The L-shaped wheel supports standard ``write_first_stage_solution``,
``write_tree_solution`` and ``write_tree_nonants`` methods and application writer
callbacks. Certified scenario solutions remain on their owning hub or master
ranks. ``scenario_denouement`` receives the restored incumbent with the original
application objective and variable domains after solver/extension finalization.
An explicit embedded master must provide complete original-variable mappings in
``MasterModel.scenario_solution_variables`` for application-model output.

``solve_lshaped`` returns the completed wheel as ``result.wheel``. Prefer its
standard distributed writers for large solutions. The optional
``result.local_scenario_solutions`` accessor builds and caches named local
dictionaries only when requested; ``result.write_scenario_solutions`` explicitly
gathers them for JSON output. Retaining the result also retains its wheel and
local model/solver objects.

Legacy L-shaped class
^^^^^^^^^^^^^^^^^^^^^

The legacy implementation is available through
``cfg_vanilla.legacy_lshaped_hub`` or ``--lshaped-hub --lshaped-legacy``.
Its implementation lives in ``mpisppy.opt.lshaped_legacy``; the established
``from mpisppy.opt.lshaped import LShapedMethod`` import remains supported.

.. automodule:: mpisppy.opt.lshaped_legacy
   :members:
   :undoc-members:
   :show-inheritance:
      


Mid-level
---------

Most developers will not want to interact directly with mid-level classes; however,
they are important to code contributors and to developers who want to create their
own extensions.


phbase.py
^^^^^^^^^

This is the base class for PH and PH-like algorithms.

.. automodule:: mpisppy.phbase
   :members:
   :undoc-members:
   :show-inheritance:

.. _`SPBase`:
      
spbase.py
^^^^^^^^^

SPBase is the base class for many algorithms.

.. automodule:: mpisppy.spbase
   :members:
   :undoc-members:
   :show-inheritance:

scenario_tree.py
^^^^^^^^^^^^^^^^

This provides services for the scenario tree.

.. automodule:: mpisppy.scenario_tree
   :members:
   :undoc-members:
   :show-inheritance:

Low Level
---------

Most developers will not need to understand the low-level classes.

spcommunicator
^^^^^^^^^^^^^^

This class handles communication between ranks.

.. automodule:: mpisppy.cylinders.spcommunicator
   :members:
   :undoc-members:
   :show-inheritance:

spoke
^^^^^

.. automodule:: mpisppy.cylinders.spoke
   :members:
   :undoc-members:
   :show-inheritance:

hub
^^^

.. automodule:: mpisppy.cylinders.hub
   :members:
   :undoc-members:
   :show-inheritance:
   
