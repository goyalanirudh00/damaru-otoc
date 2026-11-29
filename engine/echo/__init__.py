"""Echo simulator plug-ins, chosen by protocol['echo_type']."""
from . import tardis_exact

PLUGINS = {"tardis_exact": tardis_exact.simulate_echo}


def simulate_echo(D, protocol, spins, *, return_cone=False):
    return PLUGINS[protocol["echo_type"]](D, protocol, spins, return_cone=return_cone)
