# 落羽杉 · Hexo 源码

文章写在 `source/_posts/*.md`，先写 Markdown，再构建静态页面。主题锁定在安知鱼 1.6.12；站点覆盖配置在 `_config.anzhiyu.yml`。

```sh
git submodule update --init --depth=1
npm ci
npm run build
```

构建需安装 Node.js 和 Pandoc。生成内容在 `public/`，不直接在生成文件上改正文。发布仓库为 `AdAstraAbyssoque/blog-raincedar`；`AdAstraAbyssoque.github.io` 是独立学术主页，不能作为此仓库的部署目标。
