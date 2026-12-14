"""Radio audit checks use only observations available to a policy."""

from .delivery_radio_labels import decode_report


def test_survey_azimuth_from_rotated_scanner():
    text = (
        "The chassis compass reads WEST. The turntable points 90 degrees counterclockwise. "
        "The beacon cluster is +90.0 degrees from scanner forward."
    )
    assert decode_report(text) == ("scout", "EAST")


def test_station_uses_newest_report_in_rotated_chart():
    text = (
        "acquired tick 45, mast compass NORTH | acquired tick 0, mast compass SOUTH. "
        "My chart at the same mast faces EAST. LEFT=IVORY; RIGHT=AMBER; AHEAD=COBALT; BEHIND=JADE."
    )
    assert decode_report(text) == ("explorer", "IVORY")
