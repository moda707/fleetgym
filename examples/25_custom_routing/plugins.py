"""A routing decision of your own, inherited from `NextNode`: a template."""

import fleetgym as fg


@fg.register_routing_decision("direct_or_via_depot")
class DirectOrViaDepot(fg.NextNode):
    """To customer i directly, or through the depot to unload first (Dastpak, Errico and Jabali).

    The actions of `NextNode` (one per node) come first; the same number again goes through the depot.
    """

    def size(self):
        """Twice the actions of `NextNode`."""
        return 2 * super().size()

    def stops(self, action, info, vehicle):
        """What an action means now; None: it is not offered."""
        direct = super().size()
        if action < direct:
            return super().stops(action, info, vehicle)  # as with next_node
        customer = action - direct
        van = info.vehicle(vehicle)
        if customer == 0 or van.node == 0 or van.load >= van.capacity:
            return None  # already at the depot, or full: it has to go there anyway
        return (0, customer)
