"""Prepare local alternatives for the joint destination model."""

from .joint_candidates import configure_inputs, prepare_candidates, validate_inputs


def configure(context):
    configure_inputs(context)


def execute(context):

    # Prepare aligned alternatives once; joint training reuses the arrays.

    return prepare_candidates(context, "local")


def validate(context):
    return validate_inputs(context)
