"""检查导航清理不会把比喻词或正文当模板删除。"""
import unittest
from clean_wikinews import clean

class CleaningTests(unittest.TestCase):
    def test_nested_navigation_and_source_removed(self):
        text = '{{date|2025年1月1日}}\n{{#ifeq:x|x|导航{{子模板|不要保留}}}}\n[[File:a.jpg|thumb|配图]]\n[[气温|气温]]下降，市场行情也“降温”。\n== 消息來源 ==\n其他新闻'
        body, flags = clean(text)
        self.assertEqual(body, '气温下降，市场行情也“降温”。')
        self.assertEqual(flags, ['short_body_under_100_chars'])

    def test_unclosed_template_flagged(self):
        _, flags = clean('正文{{未闭合')
        self.assertIn('unbalanced_template', flags)

    def test_long_plain_body_preserved(self):
        text = '这是正文。' * 30
        self.assertEqual(clean(text), (text, []))

    def test_reference_not_kept(self):
        body, _ = clean('真实正文<ref>不应进入正文的引用</ref>。')
        self.assertEqual(body, '真实正文。')

    def test_nested_image_caption_removed_inline_words_kept(self):
        body, _ = clean('保存{{w|契丹文}}及{{w|元朝|元}}代文字。[[File:a.jpg|说明有[[内部链接]]，摄于2020年]]后续正文。')
        self.assertEqual(body, '保存契丹文及元代文字。后续正文。')

    def test_related_reading_removed(self):
        body, _ = clean('真实正文\n== 延伸閱讀 ==\n无关标题')
        self.assertEqual(body, '真实正文')

if __name__ == '__main__':
    unittest.main()
