.. _release_workflow:

Release workflow
================

This page describes the lightweight manual release process for HydroMT-SFINCS.
It covers release candidates (RCs) and final releases; it does not use the
automated release-branch workflows from HydroMT core.

The package version is defined by ``__version__`` in
``hydromt_sfincs/__init__.py``. Release tags start with ``v``. For example,
the release branch and tags for version ``2.0.0`` are
``release/v2.0.0``, ``v2.0.0-rc1``, and ``v2.0.0``.

For maintenance releases, reuse the branch for the release series, such as
``release/v2.0`` for 2.0.x. Select fixes from ``main`` rather than merging it
wholesale when the branch intentionally excludes changes. Check whether each
selected change depends on excluded functionality.

Release candidate
-----------------

1. Merge the changes intended for the release into ``main`` through the usual
   pull-request process. Bring the intended changes onto the release branch
   and run or check the CI tests there. Create the release branch from ``main``
   if it does not exist yet. For a maintenance branch that excludes changes,
   select fixes individually instead of merging ``main`` wholesale.
2. Set ``__version__`` in ``hydromt_sfincs/__init__.py`` to the next candidate
   version, such as ``2.0.0-rc4``. Update the top heading in
   ``docs/changelog.rst`` to match and ensure the candidate's changes are
   described.
3. Commit and push the version and changelog updates to the release branch.
   Tag that commit and push the tag:

   .. code-block:: console

      git tag -a v2.0.0-rc4 -m "Release candidate 4 for v2.0.0"
      git push origin release/v2.0.0
      git push origin v2.0.0-rc4

   Use the appropriate version and RC number, and do not reuse an existing
   tag. Pushing a ``v*`` tag starts the publish workflow: it builds and checks
   the package, then uploads it to TestPyPI.
4. To make the candidate available as a GitHub pre-release, create and publish
   a pre-release using that tag. Note that publishing any GitHub release,
   including a pre-release, also triggers the workflow to upload the package
   to PyPI. The documentation workflow also publishes the versioned candidate
   documentation, but does not change the ``latest`` or ``stable`` aliases.
5. Test the candidate and make any required fixes on the release branch.
   Apply those fixes to ``main`` as well. If the release branch excludes
   changes present on ``main``, do not merge it back wholesale.

Final release
-------------

1. Once the release candidate is accepted, make sure the release branch
   contains all intended changes and fixes. Run or check the CI tests.
2. Set ``__version__`` to the final version (for example, ``2.0.0``). Update
   the changelog heading with the final version and release date, and finalize
   the release notes.
3. Commit and push these updates to the release branch. Create and push a tag
   on that commit:

   .. code-block:: console

      git tag -a v2.0.0 -m "HydroMT-SFINCS v2.0.0"
      git push origin release/v2.0.0
      git push origin v2.0.0

   Pushing the tag builds and checks the package and uploads it to TestPyPI.
4. Create a GitHub release from the final tag and publish it as a regular
   release, not a pre-release. This triggers the package upload to PyPI.
   The documentation workflow publishes the versioned documentation and
   attempts to update the ``stable`` alias. It does not update the version
   switcher. After the documentation build succeeds, add the new version to
   the root ``switcher.json`` on the ``gh-pages`` branch. For example:

   .. code-block:: json

      {
        "name": "v2.0.0",
        "version": "v2.0.0",
        "url": "https://deltares.github.io/hydromt_sfincs/v2.0.0/"
      }

   Preserve the existing entries and valid JSON syntax. To update the
   ``gh-pages`` branch locally:

   .. code-block:: console

      git fetch origin
      git switch gh-pages
      # edit switcher.json
      git add switcher.json
      git commit -m "Add v2.0.0 to docs version switcher"
      git push origin gh-pages

   Use the actual release version in the entry and commit message. If branch
   protection prevents a direct push, make the change through a pull request.
   Check the versioned documentation, the switcher, and the ``stable`` alias;
   a successful Actions run alone does not confirm that the alias points to
   the new release. The current deployment uses ``destination_dir: stable``.
   When ``stable`` is a symlink on ``gh-pages``, verify that the deployment
   has advanced its target rather than writing through the existing symlink.
5. This repository does not have HydroMT core's automated
   `record-release workflow <https://deltares.github.io/hydromt/latest/dev/core_dev/release.html>`_.
   After the final release, transfer release-only fixes and release bookkeeping
   to ``main``. If the release branch intentionally excludes changes present
   on ``main``, select the changes individually instead of merging the branch
   back, which could remove those changes. Set ``__version__`` on ``main`` to
   the next development version, using a ``.dev0`` suffix (for example,
   ``2.1.0.dev0``). Add a fresh unreleased section to the changelog with
   ``Added``, ``Changed``, ``Fixed``, ``Deprecated``, and ``Removed``
   subsections.
6. Successful documentation builds from ``main`` update the ``latest`` alias.
   The stable deployment runs only for a published, non-prerelease GitHub
   release. Verify that ``stable`` points to the latest final version and
   that the historical version directories remain intact.
