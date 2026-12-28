Building EvoRBF documentation
=============================

Use Python 3.12 from the repository root. A shallow clone includes the
release guides and their API snapshots.

.. code-block:: console

   $ python -m pip install -r docs/requirements.txt
   $ python -m sphinx -W --keep-going -b html docs/source docs/build/html
   $ python -m sphinx -W -b doctest docs/source docs/build/doctest
   $ python docs/check_links.py docs/build/html

Open ``docs/build/html/index.html`` locally or download the ``evorbf-docs``
artifact from a successful GitHub Actions run. Read the Docs builds the
same source from its configured default branch.

Adding an archived release
--------------------------

1. Fetch the release tags with ``git fetch --tags``.
2. Create ``docs/source/versions/X.Y.Z.rst`` with a tested installation
   command, a version-specific example and an ``.. include:: X.Y.Z.inc``
   directive. Add the page to the versions toctree in ``docs/source/index.rst``.
3. Run ``python docs/freeze_api.py`` with Python 3.12. It reads class and
   method signatures from the corresponding ``vX.Y.Z`` Git tag. Review and
   commit the new include with the guide. Older snapshots must stay unchanged.
4. Rebuild and verify the site. CI runs ``python docs/freeze_api.py --check``
   with all tags available. The version selector is derived from the guide
   filenames.

The archive is part of every current HTML build, including offline copies.
Separate Read the Docs URLs of the form ``/en/vX.Y.Z/`` require activation
and a successful build of that tag on Read the Docs. The selector uses
local pages so historical dependency constraints cannot break the current build.
