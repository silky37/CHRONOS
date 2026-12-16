import json
import unittest
from unittest.mock import MagicMock, Mock, mock_open, patch

with patch.dict('sys.modules', torch=MagicMock(), transformers=Mock(), tqdm=Mock()):
    from curriculum_learning.decoder.MaScQA import evaluate_mascqa as evaluator


class GenerationLimitTest(unittest.TestCase):
    @patch.object(evaluator, 'tqdm', new=lambda rows, **kwargs: rows)
    @patch.object(evaluator, 'load_model')
    @patch.object(evaluator, 'save_results')
    def test_cli_limit_matches_generation_and_saved_config(self, save, load):
        data = json.dumps({'questions': [{
            'question_id': 1, 'question_type': 'MCQ', 'question_text': 'Choose A.',
            'category': 'test', 'correct_answer': 'A',
        }]})
        model = Mock()
        model.generate.return_value = [[1, 2]]
        tokenizer = Mock()
        input_ids = Mock()
        input_ids.to.return_value.shape = (1, 1)
        tokenizer.return_value = {'input_ids': input_ids}
        tokenizer.decode.return_value = '[A]'
        load.return_value = model, tokenizer

        cot = ['--prompt_type', 'cot', '--max_tokens', '1024']
        for flags, expected in [([], 512), (cot, 1024)]:
            with self.subTest(flags=flags):
                model.generate.reset_mock()
                save.reset_mock()
                argv = ['evaluate_mascqa.py', '--model', 'test', *flags]
                with patch('sys.argv', argv), patch('builtins.open', mock_open(read_data=data)):
                    evaluator.main()

                model.generate.assert_called_once()
                save.assert_called_once()
                self.assertEqual(model.generate.call_args.kwargs['max_new_tokens'], expected)
                self.assertEqual(save.call_args.args[2]['max_tokens'], expected)
