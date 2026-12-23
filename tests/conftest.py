import pytest

from src.data import load_data, split_data


@pytest.fixture(scope="session")
def data():
    return load_data()


@pytest.fixture(scope="session")
def split(data):
    return split_data(*data)
