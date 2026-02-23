import pytest
from unittest.mock import patch, MagicMock
from ticl.prediction.tabflex import TabFlex

def test_tabflex_passes_device():
    # Mock fetch_model to avoid download
    with patch("ticl.prediction.tabflex.fetch_model") as mock_fetch:
        # Mock TabPFNClassifier to capture device argument
        with patch("ticl.prediction.tabflex.TabPFNClassifier") as mock_tabpfn:
            # Test with explicit device='cpu'
            tf = TabFlex(device='cpu')

            # Verify TabPFNClassifier was initialized with device='cpu'
            # TabFlex creates 3 classifiers: tabflexh1k, tabflexl100, tabflexs100
            assert mock_tabpfn.call_count == 3
            for call in mock_tabpfn.call_args_list:
                assert call.kwargs['device'] == 'cpu'

def test_tabflex_passes_device_cuda():
    # Mock fetch_model to avoid download
    with patch("ticl.prediction.tabflex.fetch_model") as mock_fetch:
        # Mock TabPFNClassifier to capture device argument
        with patch("ticl.prediction.tabflex.TabPFNClassifier") as mock_tabpfn:
            # Test with explicit device='cuda'
            tf = TabFlex(device='cuda')

            # Verify TabPFNClassifier was initialized with device='cuda'
            assert mock_tabpfn.call_count == 3
            for call in mock_tabpfn.call_args_list:
                assert call.kwargs['device'] == 'cuda'

def test_tabflex_default_device():
    # Mock fetch_model to avoid download
    with patch("ticl.prediction.tabflex.fetch_model") as mock_fetch:
        # Mock TabPFNClassifier to capture device argument
        with patch("ticl.prediction.tabflex.TabPFNClassifier") as mock_tabpfn:
            # Mock torch.cuda.is_available
            with patch("torch.cuda.is_available", return_value=False):
                # Test with default device (None)
                tf = TabFlex()

                # Verify TabPFNClassifier was initialized with device='cpu' (since cuda not available)
                assert mock_tabpfn.call_count == 3
                for call in mock_tabpfn.call_args_list:
                    assert call.kwargs['device'] == 'cpu'

            # Reset mocks
            mock_tabpfn.reset_mock()

            # Mock torch.cuda.is_available -> True
            with patch("torch.cuda.is_available", return_value=True):
                # Test with default device (None)
                tf = TabFlex()

                # Verify TabPFNClassifier was initialized with device='cuda'
                assert mock_tabpfn.call_count == 3
                for call in mock_tabpfn.call_args_list:
                    assert call.kwargs['device'] == 'cuda'
