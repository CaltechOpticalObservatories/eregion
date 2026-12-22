"""
Small helpers shared across CLI commands.
"""
import typer
import yaml


def parse_var_options(pairs: list[str] | None) -> dict:
    """
    Parse repeated ``--var KEY=VALUE`` options into a runtime_variables dict.

    VALUE is read as YAML, the rule a ``${NAME:default}`` in a config already uses, so the
    two agree: ``--var TRIM_SCAN_START=6`` gives the int 6, and ``--var IDENTIFIER_FUNC=null``
    gives None, which a task reads as not set. A value YAML cannot read, such as the glob
    ``*.fits``, is kept as the string it was. Quote a value that YAML would otherwise type
    to keep it a string: ``--var 'IMAGE_TYPE="no"'``.

    :param pairs: list of str, optional
        Raw ``KEY=VALUE`` strings collected from the command line. 
        May be None or empty.
    :return: dict
        Mapping of KEY -> VALUE, each value typed as YAML reads it, for passing as
        variables to FlowConfig/FlowRunner.
    :raises typer.BadParameter: If a pair holds no ``=``.
    """
    variables = {}
    for pair in pairs or []:
        key, sep, value = pair.partition("=")
        if not sep:
            raise typer.BadParameter(f"Expected KEY=VALUE, got '{pair}'")
        try:
            variables[key] = yaml.safe_load(value)
        except yaml.YAMLError:
            variables[key] = value  # globs and anything else YAML will not read
    return variables


def fail(message: str) -> None:
    """
    Print an error message to stderr and exit the CLI with a non-zero status.

    :param message: str
        Error message to display to the user.
    """
    typer.secho(f"Error: {message}", fg=typer.colors.RED, err=True)
    raise typer.Exit(code=1)
