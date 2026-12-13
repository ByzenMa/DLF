import unittest

import torch

from config import get_config_regression
from trains.singleTask.model.DLF_sle import DLF_sle


class ReliabilityGateTest(unittest.TestCase):
    def test_routing_and_gradients(self):
        args = get_config_regression("DLF_SLE", "mosi", "config/config.json")
        args.use_bert = False
        args.use_reliability_gate = False
        torch.manual_seed(42)
        baseline = DLF_sle(args).eval()
        inputs = [torch.randn(2, 50, d) for d in args.feature_dims]
        with torch.no_grad():
            expected = baseline(*inputs)["output_logit"]
        self.assertFalse(any("reliability_gate" in k for k in baseline.state_dict()))

        args.use_reliability_gate = True
        torch.manual_seed(42)
        model = DLF_sle(args).eval()
        output = model(*inputs)["output_logit"]
        self.assertTrue(torch.equal(output, expected))
        output.sum().backward()
        for layer in model.sle_layers:
            self.assertIsNone(layer.text_fusion.reliability_gate)
            for fusion in (layer.audio_fusion, layer.video_fusion):
                gate = fusion.reliability_gate
                self.assertEqual(gate.scale.item(), 0)
                self.assertTrue(torch.isfinite(gate.scale.grad))
                self.assertNotEqual(gate.scale.grad.item(), 0)
                with torch.no_grad():
                    gate.scale.fill_(0.5)

        layer = model.sle_layers[0]
        text, audio, video = [torch.randn(n, 2, model.d_l) for n in (5, 7, 9)]
        with torch.no_grad():
            first = layer(text, audio, video, text, audio, video)
            second = layer(-text, audio, video, -text, audio, video)
        for index in (1, 2):
            self.assertFalse(torch.allclose(first[index], second[index]))
        for index in (4, 5):
            self.assertTrue(torch.equal(first[index], second[index]))

    def test_switches_with_mine(self):
        args = get_config_regression("DLF_SLE", "mosei", "config/config.json")
        args.use_bert = False
        args.use_mine_loss = True
        args.use_reliability_gate = True
        inputs = [torch.randn(2, 50, d) for d in args.feature_dims]
        for args.use_sle in (False, True):
            with self.subTest(use_sle=args.use_sle):
                model = DLF_sle(args)
                self.assertEqual(model.use_reliability_gate, args.use_sle)
                result = model(*inputs)
                loss = result["output_logit"].mean() + args.mine_loss_weight * result["mine_loss"]
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
