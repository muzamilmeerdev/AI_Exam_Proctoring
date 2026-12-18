import unittest

from gadget_detector import GadgetDetector


class GadgetDetectorTests(unittest.TestCase):
    def test_accepts_gadget_near_a_detected_hand(self):
        gadget_box = (130, 120, 210, 260)
        hand_box = (100, 150, 150, 210)

        self.assertTrue(GadgetDetector._near_hand(gadget_box, hand_box))

    def test_rejects_gadget_far_from_detected_hands(self):
        gadget_box = (400, 300, 480, 430)
        hand_box = (100, 100, 150, 160)

        self.assertFalse(GadgetDetector._near_hand(gadget_box, hand_box))

    def test_accepts_phone_close_to_a_gripping_hand(self):
        phone_box = (200, 120, 280, 280)
        hand_box = (160, 230, 200, 270)

        self.assertTrue(GadgetDetector._near_hand(phone_box, hand_box))


if __name__ == "__main__":
    unittest.main()
