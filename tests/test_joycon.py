from tracker.joycon import discover


class FakeDevice:
    def open_path(self, path):
        if path == b'bad':
            raise OSError('busy')

    def close(self):
        pass


class FakeHid:
    @staticmethod
    def enumerate(vendor):
        assert vendor == 0x057E
        return [
            {'product_id': 0x2006, 'path': b'left', 'product_string': 'Joy-Con (L)'},
            {'product_id': 0x2007, 'path': b'bad', 'product_string': 'Joy-Con (R)'},
            {'product_id': 0x2009, 'path': b'other'},
        ]

    @staticmethod
    def device():
        return FakeDevice()


def test_discovery_distinguishes_open_and_detected():
    devices = discover(FakeHid)
    assert set(devices) == {'left', 'right'}
    assert devices['left'].openable
    assert not devices['right'].openable
