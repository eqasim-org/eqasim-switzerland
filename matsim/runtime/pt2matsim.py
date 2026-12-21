import hashlib
import os, os.path
import shutil
from pathlib import Path
import re

import matsim.runtime.git as git
import matsim.runtime.java as java
import matsim.runtime.maven as maven

DEFAULT_BRANCH = "dev/pt-integration"
DEFAULT_COMMIT = "f2a491d49cd376a42a0d86f8eabc609e7ca4163a"


def configure(context):
    context.stage("matsim.runtime.git")
    context.stage("matsim.runtime.java")
    context.stage("matsim.runtime.maven")

    context.config("pt2matsim_version", "26.6.1-SNAPSHOT")
    branch = context.config("pt2matsim_branch", DEFAULT_BRANCH)
    if not context.config("pt2matsim_path", ""):
        context.config("pt2matsim_commit", DEFAULT_COMMIT if branch == DEFAULT_BRANCH else None)


def execute(context):

    # Select the source version or locally supplied JAR.

    version = context.config("pt2matsim_version")
    branch  = context.config("pt2matsim_branch")
    
    if context.config("pt2matsim_path") == "":
        # Keep branch history for pinned builds so the commit survives branch advances.

        commit = context.config("pt2matsim_commit")
        if commit and not re.fullmatch(r"[0-9a-fA-F]{40}", commit):
            raise ValueError("pt2matsim_commit must be a full Git commit SHA")
        depth = [] if commit else ["--depth", "1"]
        git.run(context, [
            "clone", "--branch", branch, "--single-branch", *depth,
            "https://github.com/matsim-org/pt2matsim.git", "pt2matsim"
        ])
        repository = str(Path(context.path()) / "pt2matsim")
        if commit:
            git.run(context, ["fetch", "--depth", "1", "origin", commit], cwd=repository)
            git.run(context, ["checkout", "--detach", commit], cwd=repository)
        revision = git.run(context, ["rev-parse", "HEAD"], cwd=repository, catch_output=True)
        (Path(context.path()) / "pt2matsim_commit.txt").write_text(revision+"\n")

        # Build pt2matsim
        maven.run(context, ["package", "-Dskip.surefire.tests=true"], cwd = "%s/pt2matsim" % context.path())
        jar_path = "%s/pt2matsim/target/pt2matsim-%s-shaded.jar" % (context.path(), version)

        # Test pt2matsim
        java.run(context, "org.matsim.pt2matsim.run.CreateDefaultOsmConfig", [
            "test_config.xml"
        ], jar_path)
        
        jar_path = "%s/pt2matsim/target/pt2matsim-%s-shaded.jar" % (
                        context.path(), version
                    )
    
    else:
        filename = os.path.basename(context.config("pt2matsim_path"))
        jar_path = "%s/pt2matsim/target/%s" % (context.path(), filename)
        os.makedirs("%s/pt2matsim/target" % context.path())
        
        shutil.copy(context.config("pt2matsim_path"), jar_path)
        
    return jar_path


def validate(context):
    # A local development JAR can be rebuilt without changing its path.
    path = context.config("pt2matsim_path")
    if path:
        digest = hashlib.sha256()
        with open(path, "rb") as jar:
            for block in iter(lambda: jar.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()


def run(context, command, arguments, vm_arguments):
    jar_path = context.stage("matsim.runtime.pt2matsim")
    java.run(context, command, arguments, jar_path, vm_arguments)
