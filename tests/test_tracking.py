from bikefit.tracking import pick_person

RIDER, FITTER = (300, 300, 200, 300), (700, 300, 220, 400)


def test_first_frame_takes_largest_box():
    assert pick_person([RIDER, FITTER]) == 1


def test_stays_with_previous_person_even_if_another_is_larger():
    assert pick_person([FITTER, (310, 305, 200, 300)], previous=RIDER) == 1


def test_falls_back_to_largest_when_previous_person_is_gone():
    assert pick_person([(900, 300, 100, 100), FITTER], previous=RIDER) == 1
